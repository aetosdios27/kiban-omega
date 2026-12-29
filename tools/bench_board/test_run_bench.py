#!/usr/bin/env python3
"""The board has to refuse results that may be from another build. Needs only git, and a second."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bench


class Origins(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve() / "repo"
        self.root.mkdir()
        self.git("init", "-q")
        self.old = self.commit("src/lib.rs", "the old one")
        self.new = self.commit("src/lib.rs", "new")
        self.commit("README.md", "nothing to build")
        self.lib = self.root / "target/lib.so"
        self.write("target/lib.so", "binary", at=2000)
        patch = mock.patch.object(run_bench, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def git(self, *args):
        config = ["-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", *config, *args], cwd=self.root, text=True, capture_output=True,
                              check=True).stdout.strip()

    def write(self, name, text, at):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (at, at))

    def commit(self, name, text):
        self.write(name, text, at=1000)
        self.git("add", name)
        self.git("commit", "-qm", text)
        return self.git("rev-parse", "HEAD")

    def test_a_library_newer_than_its_sources_is_fine(self):
        self.assertIsNone(run_bench.built_from(self.lib, "HEAD"))
        # The commit after it changed no code.
        self.assertIsNone(run_bench.built_from(self.lib, self.new))
        self.write("tests/slow.rs", "not part of the library", at=3000)
        self.assertIsNone(run_bench.built_from(self.lib, "HEAD"))

    def test_the_library_of_another_commit_is_refused(self):
        self.assertIn("--commit has that of", run_bench.built_from(self.lib, self.old))

    def test_a_library_older_than_a_source_is_refused(self):
        self.write("src/lib.rs", "new", at=3000)
        self.assertIn("build it again", run_bench.built_from(self.lib, "HEAD"))

    def test_changes_without_a_commit_are_refused(self):
        self.write("src/lib.rs", "changed", at=1000)
        self.assertIn("uncommitted", run_bench.built_from(self.lib, "HEAD"))
        self.git("checkout", "-q", "src/lib.rs")
        self.write("src/more.rs", "not even added", at=1000)
        self.assertIn("uncommitted", run_bench.built_from(self.lib, "HEAD"))

    def test_a_library_from_nowhere_is_refused(self):
        with tempfile.TemporaryDirectory() as elsewhere:
            lib = Path(elsewhere) / "lib.so"
            self.assertIn("does not exist", run_bench.built_from(lib, "HEAD"))
            lib.write_text("binary")
            self.assertIn("not in a git worktree", run_bench.built_from(lib, "HEAD"))

    def test_a_chaos_report_belongs_to_one_binary(self):
        binary, report = self.root / "chaos", self.root / "report.json"
        binary.write_text('#!/bin/sh\necho "{}" > "$4"\n')
        binary.chmod(0o755)
        with mock.patch.object(run_bench, "CACHE", self.root):
            run_bench.run_chaos(report, binary)
        self.assertIsNone(run_bench.stale_chaos(report, binary))
        report.write_text('{"better": true}')
        self.assertIn("was changed", run_bench.stale_chaos(report, binary))
        with mock.patch.object(run_bench, "CACHE", self.root):
            run_bench.run_chaos(report, binary)
        binary.write_text("another build")
        self.assertIn("another build", run_bench.stale_chaos(report, binary))
        run_bench.chaos_origin(report).unlink()
        self.assertIn("nothing says", run_bench.stale_chaos(report, binary))


if __name__ == "__main__":
    unittest.main()

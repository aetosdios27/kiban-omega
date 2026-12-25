#!/usr/bin/env python3
"""Fast checks for mistakes agents have already made here more than once. See AGENTS.md, section 5.

  tools/agent-guards.py              check the repository
  tools/agent-guards.py --self-test  check that the guards still catch the original mistakes
  tools/agent-guards.py --not-live   fail if a running program uses a library built in this checkout
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MARKER = "timing-ok:"

RUNNER = re.compile(r"\b(?:macos|ubuntu|windows)-[a-z0-9][a-z0-9.-]*")
ASSERT = re.compile(r"\b(?:debug_)?assert!\s*\(")
# An upper limit below a second, or any limit on a variable that holds milliseconds or less.
SHORT_LIMIT = re.compile(
    r"<=?\s*(?:std::time::|time::)?Duration::from_(?:millis|micros|nanos)\s*\("
    r"|\bas_(?:millis|micros|nanos)\(\)\s*<=?\s*[\d_]+"
    r"|\b\w+_(?:ms|us|ns)\s*<=?\s*[\d_.]+"
)


def without_comments(text):
    """Blanks `//` comments, but keeps line numbers and `//` inside URLs."""
    return re.sub(r"(?<!:)//[^\n]*", "", text)


def first_argument(text, start):
    """The first macro argument, which is the condition; `start` is just after the bracket."""
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return text[start:i]
            depth -= 1
        elif c == "," and depth == 0:
            return text[start:i]
    return text[start:]


def short_time_limits(text):
    """Line numbers of assertions that only hold on a fast, idle machine."""
    lines = text.splitlines()
    code = without_comments(text)
    found = []
    for m in ASSERT.finditer(code):
        if SHORT_LIMIT.search(first_argument(code, m.end())):
            line = code.count("\n", 0, m.start()) + 1
            if not any(MARKER in near for near in lines[max(0, line - 2) : line]):
                found.append(line)
    return found


def runners(workflow):
    return set(RUNNER.findall(re.sub(r"#[^\n]*", "", workflow)))


def workflow_drift(ci, release):
    problems = []
    for name, text in (("ci.yml", ci), ("release.yml", release)):
        if "macos-latest" in runners(text):
            problems.append(f"{name}: uses macos-latest; name a version, as in the other workflow")
        if not re.search(r"^  CARGO_INCREMENTAL: [\"']0[\"']", text, re.M):
            problems.append(f"{name}: does not set CARGO_INCREMENTAL to \"0\"")
        if not re.search(r"^concurrency:", text, re.M):
            problems.append(f"{name}: has no concurrency group, so old runs keep their machines")
    for runner in sorted(runners(release) - runners(ci)):
        problems.append(f"release.yml: builds on {runner}, where ci.yml tests nothing")
    return problems


def live_users(root):
    """Programs that have libkiban_omega_ffi from `root`/target loaded (Linux only)."""
    found = []
    for maps in pathlib.Path("/proc").glob("[0-9]*/maps"):
        try:
            used = maps.read_text(errors="replace")
        except OSError:
            continue  # Somebody else's, or gone already.
        if re.search(re.escape(f"{root}/target/") + r"\S*libkiban_omega_ffi", used):
            found.append(int(maps.parent.name))
    return sorted(found)


def check():
    problems = []
    files = [*ROOT.glob("src/**/*.rs"), *ROOT.glob("tests/**/*.rs"), *ROOT.glob("crates/*/src/**/*.rs"), *ROOT.glob("crates/*/tests/**/*.rs")]
    assert files, "no Rust files found"
    for path in sorted(files):
        for line in short_time_limits(path.read_text(encoding="utf-8")):
            problems.append(
                f"{path.relative_to(ROOT)}:{line}: asserts a time limit below a second. Check the order of "
                f"events instead, or say why the limit is safe in a `// {MARKER} <reason>` comment."
            )
    flows = ROOT / ".github/workflows"
    problems += workflow_drift((flows / "ci.yml").read_text(), (flows / "release.yml").read_text())
    return problems


def self_test():
    # src/sched/tests.rs before 28468b2: 9.18 ms on an Intel Mac, limit 6.
    assert short_time_limits('assert!(\n    max_fg_ms < 6.0,\n    "waited {max_fg_ms:.2} ms"\n);') == [1]
    assert short_time_limits("\nassert!(t.elapsed() < Duration::from_millis(500));") == [2]
    assert short_time_limits("assert!(t.elapsed().as_millis() < 50);") == [1]
    # Limits that only stop a hang, other comparisons and explained limits are fine.
    assert not short_time_limits("assert!(t.elapsed() < Duration::from_secs(60));")
    assert not short_time_limits("assert!(x < 3, \"took {}\", y_ms < 4);")
    assert not short_time_limits("// assert!(t_ms < 5.0);")
    assert not short_time_limits(f"// {MARKER} simulated clock\nassert!(sim_ms < 5.0);")

    good = 'concurrency:\nenv:\n  CARGO_INCREMENTAL: "0"\nos: [macos-15, ubuntu-latest]\n'
    assert not workflow_drift(good, good)
    # ba8e7a0 moved ci.yml off macos-latest and left release.yml on it until #4.
    assert len(workflow_drift(good, good.replace("macos-15", "macos-latest"))) == 2
    assert len(workflow_drift(good.replace("macos-15", "macos-16"), good)) == 1
    assert len(workflow_drift(good, good.replace("CARGO_INCREMENTAL", "OTHER"))) == 1
    assert len(workflow_drift(good, good.replace("concurrency:\n", ""))) == 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("OK: the guards catch the mistakes they were written for.")
    elif sys.argv[1:] == ["--not-live"]:
        if users := live_users(ROOT):
            sys.exit(
                f"error: process {', '.join(map(str, users))} runs on a library built in {ROOT}.\n"
                "Work in a git worktree of your own; see AGENTS.md, section 5. "
                "If this is your own test program, stop it first."
            )
    elif sys.argv[1:]:
        sys.exit(__doc__)
    else:
        found = check()
        for problem in found:
            print(f"error: {problem}", file=sys.stderr)
        if found:
            sys.exit(1)
        print("OK: no short time limits in tests, and the workflows agree.")

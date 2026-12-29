#!/usr/bin/env python3
"""Fast checks for mistakes agents have already made here more than once. See AGENTS.md, section 5.

  tools/agent-guards.py              check the repository
  tools/agent-guards.py --self-test  check that the guards still catch the original mistakes
  tools/agent-guards.py --not-live   fail if a running program uses a library built in this checkout
"""

import hashlib
import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OVERRIDES = "tools/silicon_overrides.json"

RUNNER = re.compile(r"\b(?:macos|ubuntu|windows)-[a-z0-9][a-z0-9.-]*")
ASSERT = re.compile(r"\b(?:debug_)?assert!\s*\(")
# An upper limit below a second, or any limit on a variable that holds milliseconds or less.
SHORT_LIMIT = re.compile(
    r"<=?\s*(?:std::time::|time::)?Duration::from_(?:millis|micros|nanos)\s*\("
    r"|\bas_(?:millis|micros|nanos)\(\)\s*<=?\s*[\d_]+"
    r"|\b\w+_(?:ms|us|ns)\s*<=?\s*[\d_.]+"
)
# A reason has at least one word, and is not the placeholder from the documentation.
TIMING_OK = re.compile(r"\btiming-ok:(?![ \t]*<)[^\n]*[A-Za-z]{3}")

# What is not code: comments, strings (raw ones too) and characters, but not lifetimes.
NOT_CODE = re.compile(
    r"(?P<line>//[^\n]*)"
    r"|(?P<block>/\*)"
    r"|\b(?:b|c)?r(?P<hashes>#*)\".*?\"(?P=hashes)"
    r"|\"(?:\\.|[^\"\\])*\""
    r"|'(?:\\(?:x[0-9a-fA-F]{2}|u\{[^}]*\}|.)|[^\\'\n])'",
    re.S,
)


def split(text):
    """The code, with everything else blanked but each line in its place, and the comments as
    `(line, text)`."""
    code, comments, at = [], [], 0
    while m := NOT_CODE.search(text, at):
        end = m.end()
        if m["block"]:
            depth = 1
            while depth and (edge := re.compile(r"/\*|\*/").search(text, end)):
                depth += 1 if edge[0] == "/*" else -1
                end = edge.end()
            end = len(text) if depth else end
        if m["line"] or m["block"]:
            comments.append((text.count("\n", 0, m.start()) + 1, text[m.start() : end]))
        code += text[at : m.start()], re.sub(r"[^\n]", " ", text[m.start() : end])
        at = end
    return "".join(code) + text[at:], comments


def line_of(code, at):
    return code.count("\n", 0, at) + 1


def closing(code, start):
    """Where the bracket closes that is open at `start`."""
    depth = 0
    for i in range(start, len(code)):
        if code[i] in "([{":
            depth += 1
        elif code[i] in ")]}":
            if depth == 0:
                return i
            depth -= 1
    return len(code)


def first_argument(code, start):
    """The first macro argument, which is the condition; `start` is just after the bracket."""
    end, depth = closing(code, start), 0
    for i in range(start, end):
        depth += (code[i] in "([{") - (code[i] in ")]}")
        if code[i] == "," and depth == 0:
            return code[start:i]
    return code[start:end]


def short_time_limits(text):
    """Line numbers of assertions that only hold on a fast, idle machine."""
    code, comments = split(text)
    explained = {line for line, comment in comments if TIMING_OK.search(comment)}
    found = []
    for m in ASSERT.finditer(code):
        line = line_of(code, m.start())
        if SHORT_LIMIT.search(first_argument(code, m.end())) and not explained & {line - 1, line}:
            found.append(line)
    return found


def functions(code):
    """`(name, start, end)` of every function that has a body."""
    found = []
    for m in re.finditer(r"\bfn\s+(\w+)", code):
        i = m.end()
        while i < len(code) and code[i] not in "{;":
            i = closing(code, i + 1) + 1 if code[i] in "([" else i + 1
        if code[i : i + 1] == "{":
            found.append((m[1], m.start(), closing(code, i + 1) + 1))
    return found


def function_at(all_functions, at):
    around = [f for f in all_functions if f[1] <= at < f[2]]
    return max(around, key=lambda f: f[1], default=("", at, at))


def fingerprint(code):
    return hashlib.sha256(" ".join(code.split()).encode()).hexdigest()[:12]


def raw_alignments(code):
    """Types aligned to 64 or 4096 bytes by a literal: `(line, type, fingerprint)`."""
    found = []
    for m in re.finditer(r"\brepr\s*\(", code):
        arguments = code[m.end() : closing(code, m.end())]
        sizes = re.findall(r"\balign\s*\(\s*(\w+)\s*\)", arguments)
        if not any(int(s.replace("_", ""), 0 if s[1:2] in "xob" else 10) in (64, 4096) for s in sizes):
            continue
        item = re.compile(r"\b(?:struct|enum|union)\s+(\w+)[^{(;]*").search(code, m.end())
        end = item.end()
        if code[end : end + 1] in "{(":
            end = closing(code, end + 1) + 1
        found.append((line_of(code, m.start()), item[1], fingerprint(code[m.start() : end])))
    return found


def unguarded_pdep(code):
    """Uses of PDEP or PEXT that slow CPUs reach: `(line, function, fingerprint)`.

    Either the function asks `has_fast_bmi2` first, or everything that calls it here does."""
    uses = list(re.finditer(r"\b_p(?:dep|ext)_u(?:32|64)\b", code))
    if not uses:
        return []
    every = functions(code)

    def asks(function, at):
        return "has_fast_bmi2()" in re.sub(r"\s", "", code[function[1] : at])

    found = []
    for m in uses:
        statement = code[max(code.rfind(c, 0, m.start()) for c in ";{}") + 1 : m.start()]
        importing = re.match(r"\s*(?:pub\s+)?use\b", statement) or re.search(
            r"\buse\b[^;]*$", code[: m.start()]
        )
        if importing and not re.match(r"\s+as\b", code[m.end() :]):
            continue
        around = function_at(every, m.start())
        calls = [
            c.start()
            for c in re.finditer(rf"\b{around[0]}\b", code)
            if around[0] and not re.search(r"\bfn\s+$", code[: c.start()])
        ]
        if asks(around, m.start()) or calls and all(asks(function_at(every, c), c) for c in calls):
            continue
        found.append((line_of(code, m.start()), around[0], fingerprint(code[around[1] : around[2]])))
    return found


DIVISION = r"(?:/(?!=)|>>|\.div\()"
# After the division as a method, or around it as a function.
FLOOR = re.compile(rf"\bmax\s*\(\s*[1-9]\w*\s*,|{DIVISION}(?!.*{DIVISION}).*\.(?:max|clamp)\s*\(\s*[1-9]", re.S)


def workers_without_floor(code):
    """Shares of the CPUs that are 0 on a machine with one: `(line, function, fingerprint)`."""
    found, every = [], None

    def end_of_statement(at):
        depth = 0
        for i in range(at, len(code)):
            depth += (code[i] in "([{") - (code[i] in ")]}")
            if depth < 0 or depth == 0 and code[i] == ";":
                return i
        return len(code)

    for m in re.finditer(r"\bavailable_parallelism\b", code):
        every = functions(code) if every is None else every
        around = function_at(every, m.start())
        start = max(code.rfind(c, 0, m.start()) for c in ";{}") + 1
        end = end_of_statement(m.end())
        shares = [(m.start(), code[start:end])]
        # The number can also be divided later.
        if name := re.match(r"\s*let\s+(?:mut\s+)?(\w+)", code[start : m.start()]):
            for later in re.finditer(rf"\b{name[1]}\b(?:\.get\(\))?\s*{DIVISION}", code[end : around[2]]):
                at = end + later.start()
                shares.append((at, code[at : end_of_statement(at)]))
        for at, share in shares:
            if re.search(DIVISION, share) and not FLOOR.search(share):
                found.append((line_of(code, at), around[0], fingerprint(code[around[1] : around[2]])))
    return found


SILICON = {
    "align": (
        raw_alignments,
        "is aligned to a literal 64 or 4096 bytes. Use `hardware::CachePadded` to keep threads off each "
        "other's cache lines, or `hardware::PageSize` for pages",
    ),
    "pdep": (
        unguarded_pdep,
        "uses PDEP or PEXT without asking `hardware::has_fast_bmi2()`. AMD before Zen 3 has them in slow microcode",
    ),
    "workers": (
        workers_without_floor,
        "gets a share of the CPUs that is 0 on a machine with one. End it with `.max(1)`, or use `hardware::WorkerCount`",
    ),
}
# Whether an entry has to name a check that proves its reason.
CATEGORIES = {
    "layout": True,  # The type has this size and alignment on every CPU.
    "format": True,  # The number is part of a file format.
    "direct-io": False,  # A buffer for one device whose block size is known.
    "x86-padding": False,  # Keeps threads apart on x86-64 only. To be replaced by CachePadded.
}


def silicon(files, overrides):
    """Hardware assumptions in `files` (path to code) that no entry of `overrides` explains."""
    problems, used = [], set()
    known = {}
    for i, entry in enumerate(overrides):
        at = f"{OVERRIDES}: entry {i + 1}"
        if missing := {"rule", "file", "symbol", "hash", "category", "reason"} - entry.keys():
            problems.append(f"{at} has no {', '.join(sorted(missing))}")
            continue
        key = entry["rule"], entry["file"], entry["symbol"]
        at = f"{OVERRIDES}: {entry['symbol']} in {entry['file']}"
        if key in known:
            problems.append(f"{at} is there twice")
        known[key] = entry
        if entry["category"] not in CATEGORIES:
            problems.append(f"{at} has the category {entry['category']}, expected one of {', '.join(CATEGORIES)}")
        elif len(entry["reason"].split()) < 4:
            problems.append(f"{at} has no reason that says anything")
        elif CATEGORIES[entry["category"]] or "proof" in entry:
            path, _, check = entry.get("proof", "").partition("#")
            if not check or "".join(check.split()) not in "".join(files.get(path, "").split()):
                problems.append(f"{at} needs a `proof`: `<file>#<code of a test or assertion in it>`")
    for path, code in files.items():
        for rule, (find, message) in SILICON.items():
            if rule == "align" and path == "src/hardware.rs":
                continue
            for line, symbol, print_ in find(code):
                entry = known.get((rule, path, symbol))
                used.add((rule, path, symbol))
                if not entry:
                    problems.append(
                        f"{path}:{line}: `{symbol}` {message}. If it has to stay, explain it in {OVERRIDES} "
                        f"(rule {rule}, hash {print_})."
                    )
                elif entry["hash"] != print_:
                    problems.append(
                        f"{path}:{line}: `{symbol}` changed since {OVERRIDES} explained it. Check that the "
                        f"reason still holds, then set the hash to {print_}."
                    )
    for rule, path, symbol in known.keys() - used:
        problems.append(f"{OVERRIDES}: {symbol} in {path} needs no entry for {rule}, remove it")
    return problems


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


def rust_files():
    """The code and the text of every Rust file, by path."""
    found = {}
    for top in ("src", "crates", "tests", "benches", "examples", "tools"):
        for folder, folders, names in os.walk(ROOT / top):
            folders[:] = [f for f in folders if f != "target" and not f.startswith(".")]
            for name in names:
                if name.endswith(".rs"):
                    path = pathlib.Path(folder, name)
                    text = path.read_text(encoding="utf-8")
                    found[path.relative_to(ROOT).as_posix()] = text
    return dict(sorted(found.items()))


def check():
    problems = []
    files = rust_files()
    assert "src/lib.rs" in files, "no Rust files found"
    for path, text in files.items():
        for line in short_time_limits(text) if ASSERT.search(text) else ():
            problems.append(
                f"{path}:{line}: asserts a time limit below a second. Check the order of events instead, "
                "or say why the limit is safe in a `// timing-ok: <reason>` comment."
            )
    # Taking the strings and comments out of everything is slow, and few files have any of these.
    wanted = re.compile(r"\balign\s*\(|_pdep_|_pext_|available_parallelism")
    overrides = json.loads((ROOT / OVERRIDES).read_text(encoding="utf-8"))
    proofs = {str(entry.get("proof", "")).partition("#")[0] for entry in overrides}
    code = {p: split(text)[0] for p, text in files.items() if p in proofs or wanted.search(text)}
    problems += silicon(code, overrides)
    flows = ROOT / ".github/workflows"
    problems += workflow_drift((flows / "ci.yml").read_text(), (flows / "release.yml").read_text())
    if not (flows / "guards.yml").exists():
        problems.append("guards.yml: is gone, and ci.yml does not run for every change")
    elif re.search(r"^\s*paths(?:-ignore)?:", (flows / "guards.yml").read_text(), re.M):
        problems.append("guards.yml: skips some changes; the guards have to run for all of them")
    return problems


def self_test():
    """For each rule: the original mistake, ways around the rule, and code that only looks like it."""
    # src/sched/tests.rs before 28468b2: 9.18 ms on an Intel Mac, limit 6.
    assert short_time_limits('assert!(\n    max_fg_ms < 6.0,\n    "waited {max_fg_ms:.2} ms"\n);') == [1]
    assert short_time_limits("\nassert!(t.elapsed() < Duration::from_millis(500));") == [2]
    assert short_time_limits("assert!(t.elapsed().as_millis() < 50);") == [1]
    # A marker without a reason, in a string, or too far away explains nothing.
    slow = "assert!(sim_ms < 5.0);"
    assert short_time_limits(f"// timing-ok:\n{slow}") == [2]
    assert short_time_limits(f"// timing-ok: .\n{slow}") == [2]
    assert short_time_limits(f"// timing-ok: <reason>\n{slow}") == [2]
    assert short_time_limits('assert!(sim_ms < 5.0, "timing-ok: simulated clock");') == [1]
    assert short_time_limits(f'let s = "// timing-ok: simulated clock";\n{slow}') == [2]
    assert short_time_limits(f'let s = r#"\n// timing-ok: simulated clock"#;\n{slow}') == [3]
    assert short_time_limits(f"// timing-ok: simulated clock\n\n\n{slow}") == [4]
    # A string or a character cannot hide what follows it either.
    assert short_time_limits(f'let url = "http://x"; {slow}') == [1]
    assert short_time_limits(f"let quote = '\"'; {slow} let other = '\"';") == [1]
    # Limits that only stop a hang, other comparisons and explained limits are fine.
    assert not short_time_limits("assert!(t.elapsed() < Duration::from_secs(60));")
    assert not short_time_limits("assert!(x < 3, \"took {}\", y_ms < 4);")
    assert not short_time_limits("// assert!(t_ms < 5.0);\n/* /* */ assert!(t_ms < 5.0); */")
    assert not short_time_limits(f"// timing-ok: simulated clock\n{slow}")
    assert not short_time_limits(f"{slow} // timing-ok: simulated clock")

    def rules(text, path="src/a.rs", overrides=()):
        return [p for p in silicon({path: split(text)[0]}, overrides)]

    # src/algebra/horizon.rs pads watermarks for x86-64, and Apple Silicon has 128-byte lines.
    padded = "#[repr(align(64))]\nstruct Slot(AtomicU64);"
    assert len(rules(padded)) == 1
    assert len(rules(padded, "examples/a.rs")) == 1
    for other in ("repr(C, align(64))", "repr(align(0x40), C)", "repr( align( 6_4 ) )", "repr(align(4_096))"):
        assert len(rules(padded.replace("repr(align(64))", other))) == 1, other
    assert len(rules('#[cfg_attr(target_os = "linux", repr(align(64)))] struct Slot(u8);')) == 1
    assert len(rules(f"// CachePadded, FormatBlock\n{padded}")) == 1
    assert not rules(padded, "src/hardware.rs")
    assert not rules("#[repr(C, align(128))] struct A(u8); #[repr(C, align(32))] struct B(u8);")
    assert not rules(f"/// Like `#[repr(align(64))]`.\nstruct A(u8); const S: &str = \"{padded}\";")
    assert not rules("const FRAME: FormatBlock = FormatBlock::persisted(4096); const BLOCK: usize = 4_096;")

    # An entry counts for one version of one type, and has to say why.
    entry = {
        "rule": "align",
        "file": "src/a.rs",
        "symbol": "Slot",
        "hash": raw_alignments(padded)[0][2],
        "category": "x86-padding",
        "reason": "Keeps the slots of two threads apart.",
    }
    assert not rules(padded, overrides=[entry])
    assert not rules(f"// Moved, and\n{padded.replace('(Atomic', '( Atomic').replace('( ', '(')}", overrides=[entry])
    assert "changed" in rules(padded.replace("U64", "U32"), overrides=[entry])[0]
    assert len(rules(padded.replace("Slot", "Lane"), overrides=[entry])) == 2
    assert "remove it" in rules("struct Slot(u8);", overrides=[entry])[0]
    assert "reason" in rules(padded, overrides=[entry | {"reason": "ok"}])[0]
    assert "category" in rules(padded, overrides=[entry | {"category": "fine"}])[0]
    assert "proof" in rules(padded, overrides=[entry | {"category": "layout"}])[0]
    assert "proof" in rules(padded, overrides=[entry | {"category": "layout", "proof": "src/a.rs#gone()"}])[0]
    assert not rules(padded, overrides=[entry | {"category": "layout", "proof": "src/a.rs#Slot(AtomicU64)"}])

    # src/index/elias_fano.rs asked only for BMI2.
    pdep = "unsafe fn select(w: u64) -> u64 { _pdep_u64(1, w) }\n"
    ask = "fn f(w: u64) -> u64 { if %s { return unsafe { select(w) }; } slow(w) }"
    assert len(rules(pdep + ask % 'is_x86_feature_detected!("bmi2")')) == 1
    assert len(rules(pdep)) == 1
    assert len(rules(pdep + ask % "true /* has_fast_bmi2() */")) == 1
    assert len(rules(pdep + ask % 'log("has_fast_bmi2()")')) == 1
    assert len(rules(pdep + ask % "has_fast_bmi2()" + "fn g(w: u64) -> u64 { unsafe { select(w) } }")) == 1
    assert len(rules("fn f(w: u64) -> u64 { let x = _pext_u64(w, 1); if has_fast_bmi2() { x } else { 0 } }")) == 1
    assert len(rules("use std::arch::x86_64::_pdep_u64 as spread;")) == 1
    assert not rules(pdep + ask % "crate::hardware::has_fast_bmi2()")
    assert not rules("use std::arch::x86_64::{_pdep_u64, _pext_u64};\n" + pdep + ask % "has_fast_bmi2()")
    assert not rules("fn my_pdep_u64(a: u64) {} // _pdep_u64(1, 2)")

    # tests/crash_torture.rs ran no history at all on a machine with one CPU, and passed.
    share = "fn f() { let n = available_parallelism().map_or(4, |n| %s); run(n); }"
    assert len(rules(share % "(n.get() / 2).min(8)")) == 1
    assert len(rules(share % "n.get() / 2")) == 1
    assert len(rules(share % "n.get() >> 1")) == 1
    assert len(rules(share % "n.get().max(1) / 2")) == 1
    assert len(rules(share % "n.get() / 2 /* .max(1) */")) == 1
    assert len(rules(share % "(n.get() / 2).max(0)")) == 1
    assert len(rules("fn f() { let n = available_parallelism().unwrap().get(); let half = n / 2; run(half); }")) == 1
    assert not rules(share % "(n.get() / 2).max(1)")
    assert not rules(share % "(n.get() / 2).clamp(1, 8)")
    assert not rules(share % "max(1, n.get() / 2)")
    assert not rules(share % "n.get()")
    assert not rules("fn f() { let n = available_parallelism().unwrap().get(); let each = items / n; }")
    assert not rules("fn f() { let n = WorkerCount::from(hw).half().get(); }")

    good = 'concurrency:\nenv:\n  CARGO_INCREMENTAL: "0"\nos: [macos-15, ubuntu-latest]\n'
    assert not workflow_drift(good, good)
    # ba8e7a0 moved ci.yml off macos-latest and left release.yml on it until #4.
    assert len(workflow_drift(good, good.replace("macos-15", "macos-latest"))) == 2
    assert len(workflow_drift(good.replace("macos-15", "macos-16"), good)) == 1
    assert len(workflow_drift(good, good.replace("CARGO_INCREMENTAL", "OTHER"))) == 1
    assert len(workflow_drift(good, good.replace("concurrency:\n", ""))) == 1
    # A comment sets nothing, and one that names a runner uses none.
    assert len(workflow_drift(good, good.replace("  CARGO_INCREMENTAL", "  # CARGO_INCREMENTAL"))) == 1
    assert not workflow_drift(good, good + "# not macos-latest\n")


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
        print("OK: no short time limits, no unexplained hardware assumptions, and the workflows agree.")

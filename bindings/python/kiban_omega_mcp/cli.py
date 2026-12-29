"""Operator CLI for Kiban (`kiban-cli` / `python -m kiban_omega_mcp.cli`).

Subcommands:
- `ui [--port 0] [--no-open]`: inspect memory in a local browser
- `why <memory_id>`: inspect KPR1 provenance, whether it is verified, & ANSI-safe text
- `log <fact_key>`: show full bitemporal version chain for a fact
- `search <query> [--as-of <ts>] [--as-of-tx <ts>]`: hybrid & time-travel search
- `forget-fact <fact_key>`: erase every version of a fact and purge disk bytes
- `git-branch [--repo <path>]`: map current git branch/worktree 1-to-1 to a Kiban scope/branch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional

from kiban_omega import KibanOmega, MemoryId

from .keys import signing_key_or_none


def _default_dir() -> str:
    return os.environ.get(
        "KIBAN_OMEGA_DIR", str(Path.home() / ".local" / "share" / "kiban-omega")
    )


def _git_branch_context(repo: str) -> dict[str, Any]:
    def run_git(*args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    top = run_git("rev-parse", "--show-toplevel")
    head = run_git("rev-parse", "--short", "HEAD")
    repo_name = Path(top).name
    scope = f"{repo_name}:{branch}"
    tag_digest = hashlib.blake2b(scope.encode("utf-8"), digest_size=8).hexdigest()
    return {
        "repo": repo_name,
        "toplevel": top,
        "git_branch": branch,
        "head": head,
        "kiban_scope": scope,
        "branch_tag": f"git-{tag_digest}",
    }


def _detect_lanes(store_dir: str) -> int:
    p = Path(store_dir)
    if p.is_dir():
        lanes = [f for f in p.iterdir() if re.fullmatch(r"wal_lane_\d{2}\.log", f.name)]
        if lanes:
            return len(lanes)
    return 4


def run_cli(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="kiban", description="Kiban agent memory CLI")
    p.add_argument("--dir", dest="store_dir", default=_default_dir(), help="Kiban store directory")
    p.add_argument("--lanes", dest="num_lanes", type=int, default=None, help="WAL lane count (auto-detected)")
    p.add_argument("--agent", dest="agent_id", type=int, default=0, help="Agent ID (default: 0)")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_why = sub.add_parser("why", help="Inspect KPR1 provenance and verify commitment")
    p_why.add_argument("memory_id", help="32-hex memory ID")

    p_log = sub.add_parser("log", help="Show full bitemporal history of a fact_key")
    p_log.add_argument("fact_key", help="Versioned fact key (e.g. user:city)")

    p_search = sub.add_parser("search", help="Hybrid or bitemporal time-travel search")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--k", type=int, default=10)
    p_search.add_argument("--as-of", dest="as_of_valid", type=float, default=None)
    p_search.add_argument("--as-of-tx", dest="as_of_tx", type=float, default=None)

    p_ff = sub.add_parser("forget-fact", help="Erase every version of a fact_key from disk")
    p_ff.add_argument("fact_key", help="Versioned fact key")

    p_git = sub.add_parser("git-branch", help="Map current git branch/worktree to Kiban scope")
    p_git.add_argument("--repo", default=".", help="Git repository or worktree path")

    p_ui = sub.add_parser("ui", help="Inspect memory in a local browser")
    p_ui.add_argument("--port", type=int, default=0, help="Loopback port (default: automatic)")
    p_ui.add_argument("--no-open", action="store_true", help="Print the URL without opening a browser")

    args = p.parse_args(argv)
    if args.cmd == "ui" and not (0 <= args.port <= 65535 and 0 <= args.agent_id < 2**32):
        p_ui.error("expected port 0–65535 and an unsigned 32-bit agent ID")

    if args.cmd == "git-branch":
        ctx = _git_branch_context(args.repo)
        if args.as_json:
            print(json.dumps(ctx, ensure_ascii=False))
        else:
            print(f"repo={ctx['repo']} branch={ctx['git_branch']} head={ctx['head']} scope={ctx['kiban_scope']}")
        return 0

    if args.cmd == "ui":
        from .ui import StoreInUse, run_ui, store_lock

        try:
            # Before the lanes are counted: whoever has the store may still be creating them.
            with store_lock(args.store_dir):
                lanes = args.num_lanes if args.num_lanes is not None else _detect_lanes(args.store_dir)
                key = signing_key_or_none(args.store_dir)
                with KibanOmega(args.store_dir, num_lanes=lanes, signing_key=key) as db:
                    return run_ui(db, args.store_dir, args.port, args.agent_id, args.no_open)
        except StoreInUse:
            print(
                f"error: {args.store_dir} is in use, probably by an MCP session. Close it and try again.",
                file=sys.stderr,
            )
            return 1

    lanes = args.num_lanes if args.num_lanes is not None else _detect_lanes(args.store_dir)
    key = signing_key_or_none(args.store_dir)
    with KibanOmega(args.store_dir, num_lanes=lanes, signing_key=key) as db:
        if args.cmd == "why":
            mid = MemoryId.from_hex(args.memory_id)
            report = db.blame_memory(args.agent_id, mid)
            if report is None:
                print(json.dumps({"found": False, "memory_id": mid.to_hex()}) if args.as_json else "not found")
                return 1
            if args.as_json:
                print(json.dumps(report, ensure_ascii=False))
            else:
                prov = report.get("provenance") or {}
                print(
                    f"id={report['memory_id']} trust={prov.get('trust', 'none')} "
                    f"verified={str(report['verified']).lower()} ({report['verification']}) "
                    f"scope={report['scope'] or '-'}"
                )
                if report["entities"]:
                    print(f"entities={', '.join(report['entities'])}")
                print(f"not covered by the signature: {', '.join(report['unverified_fields'])}")
                print(report["safe_text"])
            return 0

        if args.cmd == "log":
            versions = db.fact_history(args.agent_id, args.fact_key)
            if args.as_json:
                print(json.dumps({"fact_key": args.fact_key, "versions": versions}, ensure_ascii=False))
            else:
                for v in versions:
                    state = "superseded" if v["superseded"] else "current"
                    print(f"[{state}] valid_from={v['valid_from']} id={v['memory_id']} :: {v['safe_text']}")
            return 0

        if args.cmd == "search":
            hits = db.search_cognitive(
                args.agent_id,
                args.query,
                k=args.k,
                as_of_valid=args.as_of_valid,
                as_of_tx=args.as_of_tx,
            )
            rows = []
            for h in hits:
                raw = db.get_id(h["memory_id"])
                rows.append(
                    {
                        "memory_id": h["memory_id"].to_hex(),
                        "score": round(h["score"], 4),
                        "superseded": h["superseded"],
                        "content": None if raw is None else raw.decode("utf-8", errors="replace"),
                    }
                )
            if args.as_json:
                print(json.dumps({"hits": rows}, ensure_ascii=False))
            else:
                for r in rows:
                    print(f"{r['score']:.4f} {r['memory_id']} :: {r['content']}")
            return 0

        if args.cmd == "forget-fact":
            deleted = db.forget_fact(args.agent_id, args.fact_key)
            out = {"fact_key": args.fact_key, "deleted": [m.to_hex() for m in deleted]}
            print(json.dumps(out, ensure_ascii=False) if args.as_json else f"deleted {len(deleted)} versions")
            return 0

    return 0


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()

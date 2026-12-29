"""Unified operator CLI for Kiban (`kiban` / `kiban-cli` / `python -m kiban_omega_mcp.cli`).

Commands:
- `search <QUERY|-> [--k N] [--as-of TS] [--as-of-tx TS]`: hybrid and time-travel search
- `show <ID | --fact KEY>`: provenance and fact history (`why` and `log` are hidden aliases)
- `forget <ID | --fact KEY>`: erase a memory or every version of a fact (`forget-fact` is an alias)
- `doctor`: check store, host, lock, disk and embedder
- `draft`: show live branches (branches of the shared host, or stored branches offline)
- `ui [--port 0] [--no-open]`: inspect memory in a local browser
- `git-branch [--repo <path>]`: map current git branch/worktree to a Kiban scope

All store commands share `shared.resolve_store`, and route through the shared host
inspection socket while a host holds the store. Offline operations take `mcp.lock`
before opening the store.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Tuple

from kiban_omega import KibanOmega, KibanOmegaError, MemoryId

from . import shared
from .inspection import CALL_TIMEOUT_SECS, NOT_FOUND, InspectionClient, InspectionError
from .keys import signing_key_or_none

HELP_TEXT = """kiban: local agent memory

usage:
  kiban search <QUERY|-> [--k N] [--as-of TS] [--as-of-tx TS]
  kiban show <ID> | --fact KEY
  kiban forget <ID> | --fact KEY
  kiban doctor
  kiban draft
  kiban ui [--port N] [--no-open]
  kiban git-branch [--repo PATH]

with no command and a terminal on stdin, kiban prints this help; with piped stdin it
starts the MCP server.

global options, before or after the command:
  --dir PATH     store directory
  --agent ID     agent id (default 0)
  --json         emit JSON on stdout
"""

HOST_RETRY_SECS = 5.0
MAX_K = 1000

_TERMINAL_ESCAPES = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]?"
    r"|(?:\x1b[\]PX^_]|[\x90\x98\x9d-\x9f]).*?(?:\x07|\x9c|\x1b\\|\Z)"
    r"|\x1b[ -/]*[0-~]?",
    re.DOTALL,
)


def sanitize_terminal(value: Any) -> str:
    """Strip terminal escapes, control characters, newlines, bidi and zero-width characters."""
    if not isinstance(value, str):
        value = str(value)
    text = _TERMINAL_ESCAPES.sub("", value)
    kept: List[str] = []
    for ch in text:
        category = unicodedata.category(ch)
        if category in ("Cc", "Zl", "Zp"):
            kept.append(" ")
        elif category.startswith("C"):
            continue  # Bidi controls, zero-width characters, lone surrogates.
        else:
            kept.append(ch)
    return " ".join("".join(kept).split())


def print_help() -> None:
    sys.stdout.write(HELP_TEXT)


def _emit_json(value: Any) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False) + "\n")


def _fail(message: str, code: int = 2) -> int:
    print(f"error: {sanitize_terminal(message)}", file=sys.stderr)
    return code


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


def _has_nul(*values: Optional[str]) -> bool:
    return any(isinstance(v, str) and "\0" in v for v in values)


def _read_stdin_text() -> str:
    stream = sys.stdin
    if stream is None:
        raise ValueError("stdin is unavailable")
    buf = getattr(stream, "buffer", None)
    if buf is not None:
        raw = buf.read()
        if isinstance(raw, bytes):
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                raise ValueError("stdin is not valid UTF-8") from None
        return str(raw)
    text = stream.read()
    if isinstance(text, bytes):
        try:
            return text.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("stdin is not valid UTF-8") from None
    return str(text)


def _validate_fact(value: str, option: str = "--fact") -> Optional[str]:
    if _has_nul(value):
        _fail(f"{option} must not contain NUL bytes")
        return None
    key = value.strip()
    if not key:
        _fail(f"{option} must not be empty")
        return None
    return key


def _validate_memory_id(value: str, option: str = "memory id") -> Optional[MemoryId]:
    if _has_nul(value):
        _fail(f"{option} must not contain NUL bytes")
        return None
    try:
        return MemoryId.from_hex(value)
    except ValueError:
        _fail(f"not a memory id (32 hex digits): {value!r}")
        return None


@contextlib.contextmanager
def _offline_db(store_dir: str, num_lanes: Optional[int] = None) -> Iterator[KibanOmega]:
    guard = shared.secret_guard_mode()
    with shared.exclusive_lock(store_dir):
        key = signing_key_or_none(store_dir)
        lanes = num_lanes if num_lanes is not None else _detect_lanes(store_dir)
        try:
            db = KibanOmega(
                store_dir, num_lanes=lanes, signing_key=key, secret_guard=guard
            )
        except (KibanOmegaError, OSError, PermissionError, ValueError) as e:
            raise shared.StoreError(4, f"cannot open store {store_dir}: {e}") from None
        try:
            yield db
        finally:
            with contextlib.suppress(Exception):
                db.close()


def _with_store(
    store_dir: str,
    num_lanes: Optional[int],
    host_fn: Callable[[InspectionClient], Any],
    offline_fn: Callable[[KibanOmega], Any],
) -> Any:
    """Use the live host when one owns the store; otherwise take the lock and open offline."""
    host_error: Optional[OSError] = None
    try:
        with InspectionClient(store_dir) as host:
            return host_fn(host)
    except OSError as e:
        host_error = e
    try:
        with _offline_db(store_dir, num_lanes) as db:
            return offline_fn(db)
    except shared.StoreLocked:
        pass
    # The lock is held, but the inspection socket may still be starting or restarting.
    deadline = time.monotonic() + HOST_RETRY_SECS
    while time.monotonic() < deadline:
        time.sleep(0.05)
        try:
            with InspectionClient(store_dir) as host:
                return host_fn(host)
        except OSError:
            continue
    detail = f": {host_error}" if host_error else ""
    raise shared.StoreError(3, f"store {store_dir} is busy and no host answered{detail}")


def _inspection_exit_code(error: InspectionError) -> int:
    if error.code == NOT_FOUND:
        return 1
    if error.code == -32602:
        return 2
    return 4


def _format_hits(db: KibanOmega, hits: List[dict]) -> dict:
    rows = []
    for hit in hits:
        raw = db.get_id(hit["memory_id"])
        rows.append(
            {
                "memory_id": hit["memory_id"].to_hex(),
                "score": round(hit["score"], 4),
                "superseded": hit["superseded"],
                "content": None if raw is None else raw.decode("utf-8", errors="replace"),
            }
        )
    return {"hits": rows}


def _cmd_search(
    args: argparse.Namespace, store_dir: str, query: str
) -> int:
    params = {
        "agent_id": args.agent_id,
        "query": query,
        "k": args.k,
        "as_of_valid": args.as_of_valid,
        "as_of_tx": args.as_of_tx,
    }

    def host_fn(host: InspectionClient) -> dict:
        return host.call("search", **params)

    def offline_fn(db: KibanOmega) -> dict:
        hits = db.search_cognitive(
            args.agent_id,
            query,
            k=args.k,
            as_of_valid=args.as_of_valid,
            as_of_tx=args.as_of_tx,
        )
        return _format_hits(db, hits)

    try:
        result = _with_store(store_dir, args.num_lanes, host_fn, offline_fn)
    except shared.StoreError as e:
        return _fail(str(e), e.code)
    except InspectionError as e:
        return _fail(str(e), _inspection_exit_code(e))
    except (KibanOmegaError, OSError, PermissionError) as e:
        return _fail(f"search failed: {e}", 4)

    rows = result.get("hits", [])
    if args.as_json:
        _emit_json({"hits": rows})
    else:
        for row in rows:
            content = row.get("content")
            content_text = "" if content is None else sanitize_terminal(content)
            score = row.get("score")
            score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "-"
            sys.stdout.write(
                f"{score_text} {sanitize_terminal(row.get('memory_id'))} :: {content_text}\n"
            )
    return 0


def _cmd_show(args: argparse.Namespace, store_dir: str, mode: str, target: Any) -> int:
    if mode == "fact":
        fact_key = target

        def host_fn(host: InspectionClient) -> dict:
            return host.call(
                "fact_history", agent_id=args.agent_id, fact_key=fact_key
            )

        def offline_fn(db: KibanOmega) -> dict:
            return {
                "fact_key": fact_key,
                "versions": db.fact_history(args.agent_id, fact_key),
            }

        try:
            result = _with_store(store_dir, args.num_lanes, host_fn, offline_fn)
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        except InspectionError as e:
            return _fail(str(e), _inspection_exit_code(e))
        except (KibanOmegaError, OSError, PermissionError) as e:
            return _fail(f"show failed: {e}", 4)

        versions = result.get("versions", [])
        if args.as_json:
            _emit_json({"fact_key": fact_key, "versions": versions})
        else:
            for version in versions:
                state = "superseded" if version.get("superseded") else "current"
                sys.stdout.write(
                    f"[{state}] valid_from={sanitize_terminal(version.get('valid_from'))} "
                    f"id={sanitize_terminal(version.get('memory_id'))} :: "
                    f"{sanitize_terminal(version.get('safe_text') or '')}\n"
                )
        return 0

    mid: MemoryId = target
    mid_hex = mid.to_hex()

    def host_fn(host: InspectionClient) -> Optional[dict]:
        try:
            return host.call("blame", memory_id=mid_hex, agent_id=args.agent_id)
        except InspectionError as e:
            if e.code == NOT_FOUND:
                return None
            raise

    def offline_fn(db: KibanOmega) -> Optional[dict]:
        return db.blame_memory(args.agent_id, mid)

    try:
        report = _with_store(store_dir, args.num_lanes, host_fn, offline_fn)
    except shared.StoreError as e:
        return _fail(str(e), e.code)
    except InspectionError as e:
        return _fail(str(e), _inspection_exit_code(e))
    except (KibanOmegaError, OSError, PermissionError) as e:
        return _fail(f"show failed: {e}", 4)

    if report is None:
        if args.as_json:
            _emit_json({"found": False, "memory_id": mid_hex})
        else:
            print("not found")
        return 1
    if args.as_json:
        _emit_json(report)
        return 0
    prov = report.get("provenance") or {}
    sys.stdout.write(
        f"id={sanitize_terminal(report.get('memory_id'))} "
        f"trust={sanitize_terminal(prov.get('trust', 'none'))} "
        f"verified={str(report.get('verified')).lower()} "
        f"({sanitize_terminal(report.get('verification'))}) "
        f"scope={sanitize_terminal(report.get('scope') or '-')}\n"
    )
    if report.get("entities"):
        entities = ", ".join(str(e) for e in report["entities"])
        sys.stdout.write(f"entities={sanitize_terminal(entities)}\n")
    unverified = ", ".join(str(f) for f in report.get("unverified_fields", []))
    sys.stdout.write(f"not covered by the signature: {sanitize_terminal(unverified)}\n")
    sys.stdout.write(f"{sanitize_terminal(report.get('safe_text') or '')}\n")
    return 0


def _cmd_forget(args: argparse.Namespace, store_dir: str, mode: str, target: Any) -> int:
    if mode == "fact":
        fact_key = target

        def host_fn(host: InspectionClient) -> dict:
            return host.call(
                "forget_fact", agent_id=args.agent_id, fact_key=fact_key
            )

        def offline_fn(db: KibanOmega) -> dict:
            deleted = db.forget_fact(args.agent_id, fact_key)
            db.sync_all()
            return {"fact_key": fact_key, "deleted": [mid.to_hex() for mid in deleted]}

        try:
            result = _with_store(store_dir, args.num_lanes, host_fn, offline_fn)
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        except InspectionError as e:
            return _fail(str(e), _inspection_exit_code(e))
        except (KibanOmegaError, OSError, PermissionError) as e:
            return _fail(f"forget failed: {e}", 4)

        deleted = result.get("deleted", [])
        if args.as_json:
            _emit_json({"fact_key": fact_key, "deleted": deleted})
        elif deleted:
            sys.stdout.write(f"deleted {len(deleted)} versions\n")
        else:
            sys.stdout.write("not found\n")
        return 0 if deleted else 1

    mid: MemoryId = target
    mid_hex = mid.to_hex()

    def host_fn(host: InspectionClient) -> dict:
        return host.call("forget", agent_id=args.agent_id, memory_ids=[mid_hex])

    def offline_fn(db: KibanOmega) -> dict:
        forgotten, not_found = [], []
        if db.delete_memory(args.agent_id, mid) is None:
            not_found.append(mid_hex)
        else:
            forgotten.append(mid_hex)
        db.purge_deleted()
        db.sync_all()
        return {"forgotten": forgotten, "not_found": not_found}

    try:
        result = _with_store(store_dir, args.num_lanes, host_fn, offline_fn)
    except shared.StoreError as e:
        return _fail(str(e), e.code)
    except InspectionError as e:
        return _fail(str(e), _inspection_exit_code(e))
    except (KibanOmegaError, OSError, PermissionError) as e:
        return _fail(f"forget failed: {e}", 4)

    forgotten = result.get("forgotten", [])
    not_found = result.get("not_found", [])
    if args.as_json:
        _emit_json({"forgotten": forgotten, "not_found": not_found})
    elif forgotten:
        sys.stdout.write(f"deleted {len(forgotten)} memory\n")
    else:
        sys.stdout.write("not found\n")
    return 0 if forgotten else 1


def _lock_state(path: str) -> Tuple[str, Optional[str]]:
    import fcntl

    try:
        with open(path, "r+", encoding="utf-8") as file:
            holder = file.read(32).strip() or None
            try:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return "held", holder
            fcntl.flock(file.fileno(), fcntl.LOCK_UN)
            return "free", holder
    except FileNotFoundError:
        return "free", None
    except OSError:
        return "held", None


def _cmd_doctor(store_dir: str, as_json: bool) -> int:
    report: dict[str, Any] = {
        "ok": True,
        "store": {"path": store_dir, "ok": True},
        "host": {"running": False, "ok": True},
        "lock": {"state": "free", "ok": True},
        "disk": {"ok": True},
        "embedder": {"configured": False, "ok": True},
    }
    exit_code: Optional[int] = None
    status: Optional[dict] = None
    stats: Optional[dict] = None
    host_error: Optional[str] = None
    try:
        with InspectionClient(store_dir) as host:
            status = host.call("status")
            stats = host.call("stats")
    except InspectionError as e:
        host_error = str(e)
        status = None
        stats = None
        report["store"] = {"path": store_dir, "ok": False, "error": host_error}
        report["ok"] = False
        exit_code = 4
    except OSError as e:
        host_error = str(e)

    if status is not None:
        report["host"] = {
            "running": True,
            "ok": True,
            "pid": status.get("pid"),
            "secret_guard": status.get("secret_guard"),
            "signer_id": status.get("signer_id"),
            "embedding_model": status.get("embedding_model"),
        }
        report["lock"] = {
            "state": "held",
            "ok": True,
            "holder": "host",
            "pid": status.get("pid"),
        }
        report["store"] = {
            "path": store_dir,
            "ok": True,
            "stats": stats if stats is not None else status.get("stats"),
        }
    elif exit_code is None:
        lock_file = os.path.join(store_dir, shared.LOCK)
        state, holder = _lock_state(lock_file) if os.path.exists(lock_file) else ("free", None)
        if state == "held":
            holder_pid = int(holder) if holder and holder.isdigit() else None
            report["lock"] = {"state": "held", "ok": False, "pid": holder_pid}
            report["store"] = {
                "path": store_dir,
                "ok": False,
                "error": "store is locked by another process",
            }
            report["ok"] = False
            exit_code = 3
        else:
            report["lock"] = {"state": "free", "ok": True}
            try:
                with _offline_db(store_dir) as db:
                    report["store"] = {"path": store_dir, "ok": True, "stats": db.stats()}
            except shared.StoreError as e:
                report["store"] = {"path": store_dir, "ok": False, "error": str(e)}
                report["ok"] = False
                exit_code = e.code
            except (KibanOmegaError, OSError, PermissionError) as e:
                report["store"] = {
                    "path": store_dir,
                    "ok": False,
                    "error": f"cannot open store: {e}",
                }
                report["ok"] = False
                exit_code = 4

    try:
        usage = shutil.disk_usage(store_dir)
        disk_ok = usage.free > 1024 * 1024
        report["disk"] = {
            "ok": disk_ok,
            "free_bytes": usage.free,
            "total_bytes": usage.total,
        }
        if not disk_ok:
            report["ok"] = False
    except OSError as e:
        report["disk"] = {"ok": False, "error": str(e)}
        report["ok"] = False

    try:
        from .embed import Embedder

        embedder = Embedder.from_env()
        if embedder is None:
            report["embedder"] = {"configured": False, "ok": True}
        else:
            report["embedder"] = {
                "configured": True,
                "ok": True,
                "model": embedder.model,
                "url": embedder.url,
            }
    except Exception as e:
        report["embedder"] = {"configured": False, "ok": False, "error": str(e)}
        report["ok"] = False

    if exit_code is None:
        exit_code = 0 if report["ok"] else 1

    if as_json:
        _emit_json(report)
    else:
        store = report["store"]
        host = report["host"]
        lock = report["lock"]
        disk = report["disk"]
        embedder = report["embedder"]
        lines = [
            f"store: {'ok' if store.get('ok') else 'error'} path={store.get('path')}"
        ]
        if store.get("error"):
            lines.append(f"store error: {store['error']}")
        if host.get("running"):
            lines.append(
                f"host: running pid={host.get('pid')} "
                f"secret_guard={host.get('secret_guard')}"
            )
        else:
            lines.append("host: not running")
        if lock.get("state") == "held":
            holder = lock.get("pid") or lock.get("holder") or "-"
            lines.append(f"lock: held ({holder})")
        else:
            lines.append("lock: free")
        if disk.get("ok"):
            gib = float(disk.get("free_bytes", 0)) / (1024 ** 3)
            total_gib = float(disk.get("total_bytes", 0)) / (1024 ** 3)
            lines.append(f"disk: {gib:.1f} GiB free of {total_gib:.1f} GiB")
        else:
            lines.append(f"disk: error {disk.get('error', '')}")
        if embedder.get("configured"):
            lines.append(
                f"embedder: configured model={embedder.get('model')} "
                f"url={embedder.get('url')}"
            )
        elif embedder.get("ok"):
            lines.append("embedder: not configured")
        else:
            lines.append(f"embedder: error {embedder.get('error', '')}")
        for line in lines:
            sys.stdout.write(f"{sanitize_terminal(line)}\n")
    return exit_code


def _cmd_draft(args: argparse.Namespace, store_dir: str) -> int:
    def host_fn(host: InspectionClient) -> dict:
        return host.call("branches", agent_id=args.agent_id)

    def offline_fn(db: KibanOmega) -> dict:
        return {"branches": db.list_memory_branches(args.agent_id)}

    try:
        result = _with_store(store_dir, args.num_lanes, host_fn, offline_fn)
    except shared.StoreError as e:
        return _fail(str(e), e.code)
    except InspectionError as e:
        return _fail(str(e), _inspection_exit_code(e))
    except (KibanOmegaError, OSError, PermissionError) as e:
        return _fail(f"draft failed: {e}", 4)

    branches = result.get("branches", [])
    if args.as_json:
        _emit_json({"branches": branches})
    elif not branches:
        sys.stdout.write("no live branches\n")
    else:
        for branch in branches:
            sys.stdout.write(
                f"branch_id={sanitize_terminal(branch.get('branch_id'))} "
                f"name={sanitize_terminal(branch.get('name') or '-')} "
                f"agent={sanitize_terminal(branch.get('agent_id'))} "
                f"tainted={str(branch.get('tainted', False)).lower()} "
                f"client={sanitize_terminal(branch.get('client') or '-')}\n"
            )
    return 0


def _add_global_options(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    missing = argparse.SUPPRESS if suppress else None
    parser.add_argument(
        "--dir", dest="store_dir", default=missing, help="Kiban store directory"
    )
    parser.add_argument(
        "--lanes",
        dest="num_lanes",
        type=int,
        default=missing,
        help="WAL lane count (auto-detected)",
    )
    parser.add_argument(
        "--agent",
        dest="agent_id",
        type=int,
        default=argparse.SUPPRESS if suppress else 0,
        help="Agent ID (default: 0)",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=argparse.SUPPRESS if suppress else False,
        help="Emit JSON output",
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kiban", description="Kiban agent memory CLI")
    _add_global_options(p, suppress=False)
    sub = p.add_subparsers(
        dest="cmd", metavar="{search,show,forget,doctor,draft,ui,git-branch}"
    )

    p_search = sub.add_parser("search", help="Hybrid or bitemporal time-travel search")
    _add_global_options(p_search, suppress=True)
    p_search.add_argument("query", help="Search query, or - to read it from stdin")
    p_search.add_argument("--k", type=int, default=10)
    p_search.add_argument("--as-of", dest="as_of_valid", type=float, default=None)
    p_search.add_argument("--as-of-tx", dest="as_of_tx", type=float, default=None)

    p_show = sub.add_parser("show", help="Show provenance by ID or fact history by key")
    _add_global_options(p_show, suppress=True)
    p_show.add_argument("memory_id", nargs="?")
    p_show.add_argument("--fact", dest="fact_key", default=None)

    # Hidden compatibility aliases: no help= argument keeps them out of the help listing.
    p_why = sub.add_parser("why")
    _add_global_options(p_why, suppress=True)
    p_why.add_argument("memory_id", nargs="?")
    p_why.add_argument("--fact", dest="fact_key", default=None)

    p_log = sub.add_parser("log")
    _add_global_options(p_log, suppress=True)
    p_log.add_argument("fact_key")

    p_forget = sub.add_parser("forget", help="Erase a memory by ID or every version of a fact")
    _add_global_options(p_forget, suppress=True)
    p_forget.add_argument("memory_id", nargs="?")
    p_forget.add_argument("--fact", dest="fact_key", default=None)

    p_ff = sub.add_parser("forget-fact")
    _add_global_options(p_ff, suppress=True)
    p_ff.add_argument("fact_key")

    p_doctor = sub.add_parser("doctor", help="Check store, host, lock, disk and embedder")
    _add_global_options(p_doctor, suppress=True)

    p_draft = sub.add_parser("draft", help="List live branches")
    _add_global_options(p_draft, suppress=True)

    p_git = sub.add_parser("git-branch", help="Map current git branch/worktree to Kiban scope")
    _add_global_options(p_git, suppress=True)
    p_git.add_argument("--repo", default=".", help="Git repository or worktree path")

    p_ui = sub.add_parser("ui", help="Inspect memory in a local browser")
    _add_global_options(p_ui, suppress=True)
    p_ui.add_argument("--port", type=int, default=0, help="Loopback port (default: automatic)")
    p_ui.add_argument(
        "--no-open", action="store_true", help="Print the URL without opening a browser"
    )
    return p


def run_cli(argv: Optional[List[str]] = None) -> int:
    p = _build_parser()
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)

    if not args.cmd:
        print_help()
        return 0

    if not (0 <= args.agent_id < 2**32):
        return _fail("--agent must be an unsigned 32-bit integer")
    if args.num_lanes is not None and not (1 <= args.num_lanes <= 65535):
        return _fail("--lanes must be between 1 and 65535")

    if args.cmd == "git-branch":
        if _has_nul(args.repo):
            return _fail("--repo must not contain NUL bytes")
        try:
            ctx = _git_branch_context(args.repo)
        except (subprocess.CalledProcessError, OSError) as e:
            return _fail(f"git-branch failed: {e}", 4)
        if args.as_json:
            _emit_json(ctx)
        else:
            sys.stdout.write(
                f"repo={sanitize_terminal(ctx['repo'])} "
                f"branch={sanitize_terminal(ctx['git_branch'])} "
                f"head={sanitize_terminal(ctx['head'])} "
                f"scope={sanitize_terminal(ctx['kiban_scope'])}\n"
            )
        return 0

    if args.cmd == "ui":
        if not (0 <= args.port <= 65535):
            return _fail("expected port 0-65535 and an unsigned 32-bit agent ID")
        try:
            store_dir = shared.resolve_store(
                args.store_dir, create=False, require_store=False
            )
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        from .ui import StoreInUse, run_ui, store_lock

        try:
            # Before the lanes are counted: whoever has the store may still be creating them.
            with store_lock(store_dir):
                lanes = (
                    args.num_lanes
                    if args.num_lanes is not None
                    else _detect_lanes(store_dir)
                )
                key = signing_key_or_none(store_dir)
                guard = shared.secret_guard_mode()
                with KibanOmega(
                    store_dir,
                    num_lanes=lanes,
                    signing_key=key,
                    secret_guard=guard,
                ) as db:
                    return run_ui(db, store_dir, args.port, args.agent_id, args.no_open)
        except StoreInUse:
            return _fail(
                f"{store_dir} is in use, probably by an MCP session. Close it and try again.",
                1,
            )
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        except (KibanOmegaError, OSError, PermissionError) as e:
            return _fail(f"cannot open store {store_dir}: {e}", 4)

    # All arguments are validated before touching the store, so usage errors are always 2.
    if args.cmd == "search":
        if args.k <= 0 or args.k > MAX_K:
            return _fail(f"--k must be between 1 and {MAX_K}")
        for name, value in (("--as-of", args.as_of_valid), ("--as-of-tx", args.as_of_tx)):
            if value is not None and not math.isfinite(value):
                return _fail(f"{name} must be a finite number")
        query = args.query
        if query == "-":
            try:
                query = _read_stdin_text()
            except ValueError as e:
                return _fail(str(e))
            query = query.rstrip("\r\n")
        if _has_nul(query):
            return _fail("query must not contain NUL bytes")
        try:
            store_dir = shared.resolve_store(
                args.store_dir, create=False, require_store=True
            )
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        return _cmd_search(args, store_dir, query)

    if args.cmd in ("show", "why"):
        memory_id = args.memory_id
        fact_key = getattr(args, "fact_key", None)
        if (memory_id is None) == (fact_key is None):
            return _fail("show takes exactly one of <ID> or --fact KEY")
        if memory_id is not None:
            if _has_nul(memory_id):
                return _fail("memory id must not contain NUL bytes")
            mid = _validate_memory_id(memory_id)
            if mid is None:
                return 2
            try:
                store_dir = shared.resolve_store(
                    args.store_dir, create=False, require_store=True
                )
            except shared.StoreError as e:
                return _fail(str(e), e.code)
            return _cmd_show(args, store_dir, "id", mid)
        key = _validate_fact(fact_key)
        if key is None:
            return 2
        try:
            store_dir = shared.resolve_store(
                args.store_dir, create=False, require_store=True
            )
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        return _cmd_show(args, store_dir, "fact", key)

    if args.cmd == "log":
        key = _validate_fact(args.fact_key, "fact_key")
        if key is None:
            return 2
        try:
            store_dir = shared.resolve_store(
                args.store_dir, create=False, require_store=True
            )
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        return _cmd_show(args, store_dir, "fact", key)

    if args.cmd in ("forget", "forget-fact"):
        if args.cmd == "forget-fact":
            memory_id = None
            fact_key = args.fact_key
        else:
            memory_id = args.memory_id
            fact_key = getattr(args, "fact_key", None)
        if (memory_id is None) == (fact_key is None):
            return _fail("forget takes exactly one of <ID> or --fact KEY")
        if memory_id is not None:
            if _has_nul(memory_id):
                return _fail("memory id must not contain NUL bytes")
            mid = _validate_memory_id(memory_id)
            if mid is None:
                return 2
            try:
                store_dir = shared.resolve_store(
                    args.store_dir, create=False, require_store=True
                )
            except shared.StoreError as e:
                return _fail(str(e), e.code)
            return _cmd_forget(args, store_dir, "id", mid)
        key = _validate_fact(fact_key)
        if key is None:
            return 2
        try:
            store_dir = shared.resolve_store(
                args.store_dir, create=False, require_store=True
            )
        except shared.StoreError as e:
            return _fail(str(e), e.code)
        return _cmd_forget(args, store_dir, "fact", key)

    try:
        store_dir = shared.resolve_store(
            args.store_dir, create=False, require_store=True
        )
    except shared.StoreError as e:
        return _fail(str(e), e.code)

    if args.cmd == "doctor":
        return _cmd_doctor(store_dir, args.as_json)

    if args.cmd == "draft":
        return _cmd_draft(args, store_dir)

    return 2


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()

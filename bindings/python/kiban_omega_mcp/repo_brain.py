"""Git-native shared memory for a repository checkout.

Shared facts live in `.kiban/mem/<scope>/<hash>.json`, one immutable record per file.
A record is content addressed by its canonical JSON bytes. Retractions are add-only
`op: "del"` files, so two branches can add or retract facts without merge conflicts.

This module never writes to the user's private store. It loads records from a worktree
only after the repository path is trusted in the user-owned trusted-repos registry.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import inspect
import json
import os
import re
import secrets
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

try:
    from .staleness import check_citation, compute_digest
except ImportError:  # pragma: no cover - direct module execution
    from staleness import check_citation, compute_digest

SCHEMA_VERSION = 1
MEM_RELATIVE = Path(".kiban") / "mem"
GITATTRIBUTES_RELATIVE = Path(".kiban") / ".gitattributes"
GITATTRIBUTES_TEXT = "mem/** -text\n"
UNSHARE_NOTICE = (
    "Add-only retraction written. Git history and earlier commits still contain the "
    "retracted records; deleting those commits requires a separate history rewrite."
)

_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_HASH_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SCOPE_BAD = re.compile(r"[^A-Za-z0-9._-]+")

_PUT_REQUIRED = {"v", "id", "op", "scope", "key", "text", "ents", "t"}
_PUT_OPTIONAL = {"cites", "sup", "requires"}
_DEL_REQUIRED = {"v", "id", "op", "scope", "of"}
_FORBIDDEN_KEYS = {
    "embedding",
    "embeddings",
    "vector",
    "vectors",
    "author",
    "authors",
    "trust",
    "score",
    "confidence",
}


class RepoBrainError(Exception):
    """Base error for the shared repository memory layer."""


class ValidationError(RepoBrainError, ValueError):
    """A record does not match the shared schema."""


class SecretRejected(RepoBrainError, PermissionError):
    """A proposal or record contains a detected secret."""

    def __init__(self, findings: Iterable[str], message: Optional[str] = None):
        self.findings = list(findings)
        if message is None:
            rules = ", ".join(self.findings) if self.findings else "secret"
            message = f"secret scanner rejected write in Reject mode ({rules})"
        super().__init__(message)


class ProposalNotFound(RepoBrainError, LookupError):
    """No proposal with that id exists in the local queue."""


class CitationError(RepoBrainError, ValueError):
    """A proposal citation is missing or no longer matches the checkout."""

    def __init__(self, status: str, cite: Mapping[str, Any]):
        self.status = status
        self.cite = dict(cite)
        super().__init__(
            f"citation {cite.get('path')}#{cite.get('symbol')} failed verification: {status}"
        )


def canonical_bytes(record: Mapping[str, Any]) -> bytes:
    """Deterministic UTF-8 JSON with sorted keys and no insignificant whitespace."""
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return (text + "\n").encode("utf-8")


def record_hash(record: Mapping[str, Any]) -> str:
    """32-hex content hash used as the record filename."""
    return hashlib.sha256(canonical_bytes(record)).hexdigest()[:32]


def sanitize_scope(scope: str) -> str:
    """Convert a scope name into one safe directory component."""
    if not isinstance(scope, str) or not scope.strip():
        raise ValidationError("scope must be a non-empty string")
    cleaned = _SCOPE_BAD.sub("-", scope.strip()).strip("-.")
    if not cleaned or cleaned in (".", ".."):
        raise ValidationError(f"scope cannot be sanitized to a directory name: {scope!r}")
    return cleaned


def _has_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, Mapping):
        return any(_has_float(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_float(v) for v in value)
    return False


def _check_forbidden_keys(value: Any, where: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ValidationError(f"{where}: forbidden field {key!r}")
            _check_forbidden_keys(item, where)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_forbidden_keys(item, where)


def validate_record(record: Mapping[str, Any]) -> None:
    """Raise ValidationError unless the record is a valid v1 put or del record."""
    if not isinstance(record, Mapping):
        raise ValidationError("record must be a JSON object")
    _check_forbidden_keys(record, "record")
    if _has_float(record):
        raise ValidationError("record contains a float; shared records are integer and text only")
    if record.get("v") != SCHEMA_VERSION or isinstance(record.get("v"), bool):
        raise ValidationError("v must equal 1")
    ident = record.get("id")
    if not isinstance(ident, str) or not _ID_RE.match(ident):
        raise ValidationError("id must be 128-bit lowercase hex (32 hex chars)")
    op = record.get("op")
    if op not in ("put", "del"):
        raise ValidationError("op must be 'put' or 'del'")
    scope = record.get("scope")
    if not isinstance(scope, str) or not scope.strip():
        raise ValidationError("scope must be a non-empty string")
    sanitize_scope(scope)

    if op == "put":
        keys = set(record)
        missing = _PUT_REQUIRED - keys
        if missing:
            raise ValidationError(f"put record is missing fields: {', '.join(sorted(missing))}")
        extra = keys - (_PUT_REQUIRED | _PUT_OPTIONAL)
        if extra:
            raise ValidationError(f"put record has unknown fields: {', '.join(sorted(extra))}")
        if not isinstance(record.get("key"), str) or not record["key"]:
            raise ValidationError("key must be a non-empty string")
        if not isinstance(record.get("text"), str):
            raise ValidationError("text must be a string")
        ents = record.get("ents")
        if not isinstance(ents, list) or not all(isinstance(e, str) for e in ents):
            raise ValidationError("ents must be a list of strings")
        timestamp = record.get("t")
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            raise ValidationError("t must be an integer millisecond timestamp")
        if "cites" in record:
            cites = record["cites"]
            if not isinstance(cites, list):
                raise ValidationError("cites must be a list")
            for cite in cites:
                if not isinstance(cite, Mapping) or set(cite) != {"path", "symbol", "digest"}:
                    raise ValidationError("each citation needs path, symbol and digest")
                if not all(isinstance(cite[k], str) and cite[k] for k in ("path", "symbol", "digest")):
                    raise ValidationError("citation fields must be non-empty strings")
                if not _HEX64_RE.match(cite["digest"]):
                    raise ValidationError("citation digest must be 64 lowercase hex chars")
        if "sup" in record:
            sup = record["sup"]
            if not isinstance(sup, list) or not all(isinstance(s, str) and _ID_RE.match(s) for s in sup):
                raise ValidationError("sup must be a list of 32-hex record ids")
        if "requires" in record:
            requires = record["requires"]
            if not isinstance(requires, list):
                raise ValidationError("requires must be a list")
            for req in requires:
                if not isinstance(req, Mapping) or set(req) != {"provider", "credential"}:
                    raise ValidationError("each requirement needs provider and credential")
                if not all(isinstance(req[k], str) and req[k] for k in ("provider", "credential")):
                    raise ValidationError("requirement fields must be non-empty strings")
    else:
        keys = set(record)
        missing = _DEL_REQUIRED - keys
        if missing:
            raise ValidationError(f"del record is missing fields: {', '.join(sorted(missing))}")
        extra = keys - _DEL_REQUIRED
        if extra:
            raise ValidationError(f"del record has unknown fields: {', '.join(sorted(extra))}")
        of = record.get("of")
        if not isinstance(of, list) or not of:
            raise ValidationError("of must be a non-empty list of record ids")
        if not all(isinstance(target, str) and _ID_RE.match(target) for target in of):
            raise ValidationError("of must contain 32-hex record ids")


def record_path(repo: Any, record: Mapping[str, Any]) -> Path:
    """Path of a record inside a checkout."""
    validate_record(record)
    return Path(repo) / MEM_RELATIVE / sanitize_scope(record["scope"]) / f"{record_hash(record)}.json"


def ensure_gitattributes(repo: Any) -> Path:
    """Ensure `.kiban/.gitattributes` keeps shared JSON byte exact on Windows."""
    path = Path(repo) / GITATTRIBUTES_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    if GITATTRIBUTES_TEXT.strip() in existing.splitlines():
        return path
    content = existing
    if content and not content.endswith("\n"):
        content += "\n"
    content += GITATTRIBUTES_TEXT
    _atomic_write(path, content.encode("utf-8"), 0o644)
    return path


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def write_record(repo: Any, record: Mapping[str, Any]) -> Path:
    """Validate and atomically write one immutable record at its content-addressed path."""
    if _has_float(record):
        raise ValidationError("record contains a float")
    validate_record(record)
    root = Path(repo)
    ensure_gitattributes(root)
    dest = root / MEM_RELATIVE / sanitize_scope(record["scope"]) / f"{record_hash(record)}.json"
    data = canonical_bytes(record)
    if dest.is_file():
        existing = dest.read_bytes()
        if existing != data:
            raise ValidationError(f"content hash collision or modified file at {dest}")
        return dest
    _atomic_write(dest, data, 0o644)
    return dest


# Trusted repository registry


def canonical_repo_path(repo: Any) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(str(repo))))


def trusted_repos_path(registry_path: Any = None) -> Path:
    if registry_path is not None:
        return Path(registry_path)
    override = os.environ.get("KIBAN_TRUSTED_REPOS")
    if override:
        return Path(override)
    return Path.home() / ".config" / "kiban" / "trusted_repos.json"


def load_trusted_repos(registry_path: Any = None) -> Dict[str, Any]:
    path = trusted_repos_path(registry_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def is_trusted_repo(repo: Any, registry_path: Any = None) -> bool:
    data = load_trusted_repos(registry_path)
    entry = data.get(canonical_repo_path(repo))
    if isinstance(entry, dict):
        return bool(entry.get("trusted", True))
    return bool(entry)


def trust_repo(repo: Any, registry_path: Any = None) -> str:
    """Explicitly trust a repository path in the local user-owned registry."""
    canonical = canonical_repo_path(repo)
    path = trusted_repos_path(registry_path)
    data = load_trusted_repos(registry_path)
    data[canonical] = {"trusted": True, "trusted_at": int(time.time() * 1000)}
    _atomic_write(
        path,
        (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        0o600,
    )
    return canonical


def untrust_repo(repo: Any, registry_path: Any = None) -> None:
    canonical = canonical_repo_path(repo)
    path = trusted_repos_path(registry_path)
    data = load_trusted_repos(registry_path)
    if canonical in data:
        del data[canonical]
        _atomic_write(
            path,
            (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            0o600,
        )


def _is_throwaway_path(canonical: str) -> bool:
    for prefix in ("/tmp", "/private/tmp"):
        if canonical == prefix or canonical.startswith(prefix + "/"):
            return True
    return False


def _trusted_repo_is_live(canonical: str) -> bool:
    if _is_throwaway_path(canonical):
        return False
    return os.path.isdir(canonical)


def list_trusted_repos(registry_path: Any = None) -> Dict[str, Any]:
    """Return the trusted-repo registry mapping, sorted by canonical path."""
    data = load_trusted_repos(registry_path)
    return {key: data[key] for key in sorted(data)}


def prune_trusted_repos(registry_path: Any = None) -> List[str]:
    """Remove nonexistent and /tmp throwaway paths from the trusted-repo registry."""
    data = load_trusted_repos(registry_path)
    removed: List[str] = []
    for key in list(data):
        canonical = canonical_repo_path(key)
        if not _trusted_repo_is_live(canonical):
            del data[key]
            removed.append(key)
    if removed:
        path = trusted_repos_path(registry_path)
        _atomic_write(
            path,
            (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            0o600,
        )
    return sorted(removed)


def validate_repo_root(repo: Any) -> Path:
    """Raise ValidationError unless repo is a directory with .git or .kiban."""
    root = Path(canonical_repo_path(repo))
    if not root.is_dir():
        raise ValidationError(f"repository directory does not exist: {root}")
    if not ((root / ".git").exists() or (root / ".kiban").exists()):
        raise ValidationError(
            f"not a git repository (no .git or .kiban found): {root}"
        )
    return root


# Resolution


def resolve_records(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Resolve live puts, retractions and competing heads without last-writer-wins."""
    all_records = [dict(r) for r in records]
    retracted_scoped: set[Tuple[str, str]] = set()
    for rec in all_records:
        if rec.get("op") == "del":
            del_scope = str(rec.get("scope", ""))
            for target in rec.get("of", []):
                retracted_scoped.add((del_scope, str(target)))
    live_puts = [
        r
        for r in all_records
        if r.get("op") == "put"
        and (str(r.get("scope", "")), str(r.get("id", ""))) not in retracted_scoped
    ]
    superseded_scoped: set[Tuple[str, str, str]] = set()
    for rec in live_puts:
        rec_scope = str(rec.get("scope", ""))
        rec_key = str(rec.get("key", ""))
        for older in rec.get("sup", []):
            superseded_scoped.add((rec_scope, rec_key, str(older)))
    current = [
        r
        for r in live_puts
        if (str(r.get("scope", "")), str(r.get("key", "")), str(r.get("id", "")))
        not in superseded_scoped
    ]
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in current:
        groups.setdefault((rec["scope"], rec["key"]), []).append(rec)
    return {
        "puts": live_puts,
        "retracted": sorted({target for _, target in retracted_scoped}),
        "current": current,
        "groups": groups,
        "disagreements": {
            key: heads for key, heads in groups.items() if len(heads) > 1
        },
    }


def _decorate(record: Mapping[str, Any], heads: List[Mapping[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(dict(record))
    out["visibility"] = "repo"
    out["disagreement"] = len(heads) > 1
    if len(heads) > 1:
        out["competing_ids"] = sorted(str(h["id"]) for h in heads)
    return out


class RepoBrain:
    """Per-worktree read overlay over `.kiban/mem/**/*.json`."""

    def __init__(self, repo: Any, registry_path: Any = None):
        self.repo = canonical_repo_path(repo)
        self.registry_path = registry_path
        self._cache: Dict[str, Tuple[Tuple[int, int, int], Dict[str, Any]]] = {}
        self._load_errors: Dict[str, str] = {}
        self.load_stats: Dict[str, int] = {
            "files": 0,
            "parsed": 0,
            "reused": 0,
            "removed": 0,
        }
        self.refresh()

    @property
    def trusted(self) -> bool:
        return is_trusted_repo(self.repo, self.registry_path)

    @property
    def load_errors(self) -> Dict[str, str]:
        return dict(self._load_errors)

    def _files(self) -> Dict[str, Path]:
        root = Path(self.repo) / MEM_RELATIVE
        if not root.is_dir():
            return {}
        found: Dict[str, Path] = {}
        for path in sorted(root.rglob("*.json")):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                found[rel] = path
        return found

    def refresh(self) -> "RepoBrain":
        """Load only added or changed files; drop removed files from the overlay."""
        if not self.trusted:
            self._cache.clear()
            self._load_errors.clear()
            self.load_stats = {"files": 0, "parsed": 0, "reused": 0, "removed": 0}
            return self
        current = self._files()
        removed = 0
        for rel in list(self._cache):
            if rel not in current:
                del self._cache[rel]
                self._load_errors.pop(rel, None)
                removed += 1
        for rel in list(self._load_errors):
            if rel not in current:
                self._load_errors.pop(rel, None)
        parsed = 0
        reused = 0
        for rel, path in current.items():
            try:
                stat = path.stat()
            except OSError as exc:
                self._cache.pop(rel, None)
                self._load_errors[rel] = f"cannot stat: {exc}"
                continue
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            cached = self._cache.get(rel)
            if cached is not None and cached[0] == signature:
                reused += 1
                continue
            try:
                raw = path.read_bytes()
                raw_text = raw.decode("utf-8")
                record = json.loads(raw_text)
                validate_record(record)
            except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
                self._cache.pop(rel, None)
                self._load_errors[rel] = str(exc)
                continue
            findings = scan_secret_findings(raw_text)
            if findings:
                self._cache.pop(rel, None)
                self._load_errors[rel] = f"detected secret ({', '.join(findings)})"
                continue
            expected_hash = record_hash(record)
            if not _HASH_RE.match(path.stem) or path.stem != expected_hash:
                self._cache.pop(rel, None)
                self._load_errors[rel] = (
                    f"filename hash mismatch: expected {expected_hash}.json"
                )
                continue
            parts = Path(rel).parts
            expected_dir = sanitize_scope(record["scope"])
            if len(parts) != 2 or parts[0] != expected_dir:
                self._cache.pop(rel, None)
                self._load_errors[rel] = (
                    f"scope/directory mismatch: scope {record['scope']!r} expects "
                    f"{expected_dir}/, found {'/'.join(parts[:-1]) or '.'}"
                )
                continue
            self._cache[rel] = (signature, record)
            self._load_errors.pop(rel, None)
            parsed += 1
        self.load_stats = {
            "files": len(current),
            "parsed": parsed,
            "reused": reused,
            "removed": removed,
        }
        return self

    def raw_records(self, refresh: bool = True) -> List[Dict[str, Any]]:
        if refresh:
            self.refresh()
        if not self.trusted:
            return []
        out = []
        for _, (_, rec) in sorted(self._cache.items()):
            item = copy.deepcopy(rec)
            item["visibility"] = "repo"
            out.append(item)
        return out

    def resolved(self, refresh: bool = True) -> Dict[str, Any]:
        return resolve_records(self.raw_records(refresh=refresh))

    def current_heads(self, scope: str, key: str, refresh: bool = True) -> List[Dict[str, Any]]:
        resolved = self.resolved(refresh=refresh)
        heads = resolved["groups"].get((scope, key), [])
        return [_decorate(rec, heads) for rec in heads]

    def facts(self, scope: Optional[str] = None, refresh: bool = True) -> List[Dict[str, Any]]:
        """Current live heads labelled visibility='repo', with disagreement flags."""
        resolved = self.resolved(refresh=refresh)
        out: List[Dict[str, Any]] = []
        for (rec_scope, _key), heads in sorted(resolved["groups"].items()):
            if scope is not None and rec_scope != scope:
                continue
            for rec in heads:
                out.append(_decorate(rec, heads))
        return out

    def disagreements(self, refresh: bool = True) -> List[Dict[str, Any]]:
        resolved = self.resolved(refresh=refresh)
        return [
            {
                "scope": scope,
                "key": key,
                "heads": [_decorate(rec, heads) for rec in heads],
            }
            for (scope, key), heads in sorted(resolved["disagreements"].items())
        ]


def load_facts(
    repo: Any, scope: Optional[str] = None, registry_path: Any = None
) -> List[Dict[str, Any]]:
    return RepoBrain(repo, registry_path=registry_path).facts(scope=scope)


# Secret scanner adapter


_DEFAULT_SECRET_RULES = [
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "aws_secret_key",
        re.compile(
            r"(?i)\baws_secret(?:_access)?_key\b\s*[:=]\s*[\"']?[A-Za-z0-9/+=]{40}\b"
        ),
    ),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,255}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    (
        "database_url",
        re.compile(
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis(?:s)?|amqp(?:s)?)"
            r"://[^\s/:@]+:[^\s/@]+@[^\s]+"
        ),
    ),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("stripe_live_key", re.compile(r"\bsk_live_[A-Za-z0-9]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    (
        "env_secret",
        re.compile(
            r"(?i)\b[A-Z0-9_]*(?:PASSWORD|PASSWD|SECRET|API_KEY|ACCESS_KEY|AUTH_TOKEN|PRIVATE_KEY)\s*=\s*[^\s\"']{8,}"
        ),
    ),
]


def default_secret_scanner(text: str) -> Dict[str, Any]:
    """Small built-in fallback scanner. Production callers can pass the Rust guard."""
    rules = [name for name, pattern in _DEFAULT_SECRET_RULES if pattern.search(text)]
    return {"action": "reject" if rules else "pass", "rules": rules}


def _call_scanner(fn: Any, text: str) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(text)
    accepts_mode = "mode" in signature.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )
    if accepts_mode:
        return fn(text, mode="reject")
    return fn(text)


def _findings_from_result(result: Any) -> List[str]:
    if result is None:
        return []
    if isinstance(result, bool):
        return ["secret"] if result else []
    if isinstance(result, Mapping):
        action = result.get("action")
        if isinstance(action, str):
            if action.lower() in ("pass", "clean", "ok", "allow"):
                return []
            rules = result.get("rules") or result.get("findings") or ["secret"]
            if isinstance(rules, str):
                rules = [rules]
            return [str(r) for r in rules] or ["secret"]
        if result.get("rejected") or result.get("is_secret") or result.get("found"):
            found = result.get("found")
            if isinstance(found, list) and found:
                return [str(x) for x in found]
            rules = result.get("rules") or result.get("findings") or ["secret"]
            if isinstance(rules, str):
                rules = [rules]
            return [str(r) for r in rules] or ["secret"]
        rules = result.get("rules") or result.get("findings")
        if rules:
            return [str(r) for r in (rules if isinstance(rules, (list, tuple, set)) else [rules])]
        return []
    if isinstance(result, str):
        return [] if result.lower() in ("", "pass", "clean", "ok", "allow") else [result]
    if isinstance(result, (list, tuple, set)):
        return [str(x) for x in result]
    return ["secret"] if result else []


def scan_secret_findings(text: str, secret_scanner: Any = None) -> List[str]:
    """Run a scanner in Reject mode and return findings, empty when the text passes.

    A scanner may be callable, or expose scan_text/scan/scrub_text/is_secret. Methods
    that accept ``mode`` are called with mode="reject". Returned dictionaries follow
    the Rust guard shape (``action`` pass/reject/redact plus ``rules``); a bare boolean
    means True when a secret was found.
    """
    if secret_scanner is None:
        return _findings_from_result(default_secret_scanner(text))
    if not isinstance(secret_scanner, str) and not hasattr(secret_scanner, "scan_text") and not hasattr(
        secret_scanner, "scan"
    ) and not hasattr(secret_scanner, "scrub_text") and not hasattr(secret_scanner, "is_secret") and callable(secret_scanner):
        return _findings_from_result(_call_scanner(secret_scanner, text))
    for method_name in ("scan_text", "scan", "scrub_text"):
        method = getattr(secret_scanner, method_name, None)
        if callable(method):
            return _findings_from_result(_call_scanner(method, text))
    method = getattr(secret_scanner, "is_secret", None)
    if callable(method):
        return _findings_from_result(_call_scanner(method, text))
    if callable(secret_scanner):
        return _findings_from_result(_call_scanner(secret_scanner, text))
    raise TypeError("secret_scanner must be callable or expose scan_text/scan/scrub_text")


# Staged proposal queue


def proposals_dir() -> Path:
    override = os.environ.get("KIBAN_PROPOSALS_DIR")
    if override:
        return Path(override)
    return Path.home() / ".local" / "share" / "kiban" / "proposals"


def proposals_path(repo: Any, directory: Any = None) -> Path:
    root = Path(directory) if directory is not None else proposals_dir()
    canonical = canonical_repo_path(repo)
    repo_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    return root / f"{repo_hash}.json"


@contextlib.contextmanager
def _queue_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    handle = open(lock_path, "a+", encoding="utf-8")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            pass
        handle.close()


def _empty_queue(repo: Any) -> Dict[str, Any]:
    return {"v": 1, "repo": canonical_repo_path(repo), "proposals": []}


def _read_queue(path: Path, repo: Any) -> Dict[str, Any]:
    if not path.is_file():
        return _empty_queue(repo)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RepoBrainError(f"cannot read proposal queue {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("proposals"), list):
        raise RepoBrainError(f"invalid proposal queue {path}")
    return data


def _write_queue(path: Path, data: Mapping[str, Any]) -> None:
    payload = (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    _atomic_write(path, payload, 0o600)


def _normalize_cites(cites: Optional[Iterable[Mapping[str, Any]]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for cite in cites or []:
        if not isinstance(cite, Mapping):
            raise ValidationError("each citation must be an object")
        item: Dict[str, str] = {}
        for field in ("path", "symbol", "digest"):
            if field in cite and cite[field] is not None:
                if not isinstance(cite[field], str) or not cite[field]:
                    raise ValidationError(f"citation {field} must be a non-empty string")
                item[field] = cite[field]
        if set(item) not in ({"path", "symbol"}, {"path", "symbol", "digest"}):
            raise ValidationError("each citation needs path and symbol, and optional digest")
        out.append(item)
    return out


def _normalize_requires(requires: Optional[Iterable[Mapping[str, Any]]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for req in requires or []:
        if not isinstance(req, Mapping) or set(req) != {"provider", "credential"}:
            raise ValidationError("each requirement needs provider and credential")
        if not all(isinstance(req[k], str) and req[k] for k in ("provider", "credential")):
            raise ValidationError("requirement fields must be non-empty strings")
        out.append({"provider": req["provider"], "credential": req["credential"]})
    return out


def propose_share(
    repo: Any,
    text: str,
    scope: str,
    key: str,
    ents: Optional[Iterable[str]] = None,
    cites: Optional[Iterable[Mapping[str, Any]]] = None,
    requires: Optional[Iterable[Mapping[str, Any]]] = None,
    reason: str = "",
    *,
    sup: Optional[Iterable[str]] = None,
    queue_dir: Any = None,
    secret_scanner: Any = None,
) -> Dict[str, Any]:
    """Queue a pending shared-fact proposal outside the repository."""
    if not isinstance(text, str):
        raise ValidationError("text must be a string")
    if not isinstance(scope, str) or not scope.strip():
        raise ValidationError("scope must be a non-empty string")
    sanitize_scope(scope)
    if not isinstance(key, str) or not key:
        raise ValidationError("key must be a non-empty string")
    if not isinstance(reason, str):
        raise ValidationError("reason must be a string")
    ent_list = list(ents or [])
    if not all(isinstance(e, str) for e in ent_list):
        raise ValidationError("ents must be strings")
    cite_list = _normalize_cites(cites)
    req_list = _normalize_requires(requires)
    sup_list = list(sup or [])
    if not all(isinstance(s, str) and _ID_RE.match(s) for s in sup_list):
        raise ValidationError("sup must contain 32-hex record ids")

    scan_parts = [text, scope, key, reason, *ent_list]
    for cite in cite_list:
        scan_parts.extend([cite.get("path", ""), cite.get("symbol", "")])
    for req in req_list:
        scan_parts.extend([req.get("provider", ""), req.get("credential", "")])
    findings = scan_secret_findings("\n".join(scan_parts), secret_scanner)
    if findings:
        raise SecretRejected(findings)

    repo_root = validate_repo_root(repo)

    for cite in cite_list:
        rel = cite["path"]
        pure = Path(rel)
        if not rel or pure.is_absolute() or ".." in pure.parts:
            raise CitationError("file_missing", cite)
        check = check_citation(cite, repo_root)
        if check["status"] != "fresh":
            raise CitationError(check["status"], cite)
        cite["digest"] = str(check["actual"])

    path = proposals_path(repo, queue_dir)
    with _queue_lock(path):
        queue = _read_queue(path, repo)
        proposal: Dict[str, Any] = {
            "id": secrets.token_hex(16),
            "status": "pending",
            "created_at": int(time.time() * 1000),
            "repo": canonical_repo_path(repo),
            "scope": scope,
            "key": key,
            "text": text,
            "ents": ent_list,
            "cites": cite_list,
            "requires": req_list,
            "reason": reason,
        }
        if sup_list:
            proposal["sup"] = sup_list
        queue["proposals"].append(proposal)
        _write_queue(path, queue)
        return copy.deepcopy(proposal)


def list_proposals(
    repo: Any, status: Optional[str] = None, queue_dir: Any = None
) -> List[Dict[str, Any]]:
    path = proposals_path(repo, queue_dir)
    with _queue_lock(path):
        queue = _read_queue(path, repo)
    out = []
    for prop in queue["proposals"]:
        if status is None or prop.get("status") == status:
            out.append(copy.deepcopy(prop))
    return out


def _locate_queue(proposal_id: str, queue_dir: Any = None) -> Tuple[Path, int, Dict[str, Any], Dict[str, Any]]:
    root = Path(queue_dir) if queue_dir is not None else proposals_dir()
    if not root.is_dir():
        raise ProposalNotFound(f"no proposal with id {proposal_id}")
    matches: List[Tuple[Path, int, Dict[str, Any], Dict[str, Any]]] = []
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("proposals"), list):
            continue
        for idx, prop in enumerate(data["proposals"]):
            if isinstance(prop, dict) and prop.get("id") == proposal_id:
                matches.append((path, idx, data, prop))
    if not matches:
        raise ProposalNotFound(f"no proposal with id {proposal_id}")
    if len(matches) > 1:
        raise RepoBrainError(f"proposal id {proposal_id} exists in multiple queues")
    return matches[0]


def accept_proposal(
    proposal_id: str,
    secret_scanner: Any = None,
    *,
    repo: Any = None,
    queue_dir: Any = None,
) -> Dict[str, Any]:
    """Promote a pending proposal into an immutable `.kiban/mem` record."""
    if repo is not None:
        path = proposals_path(repo, queue_dir)
    else:
        path = _locate_queue(proposal_id, queue_dir)[0]

    with _queue_lock(path):
        queue_repo = repo if repo is not None else None
        if queue_repo is None:
            raw = _read_queue(path, path.parent)
            queue_repo = raw.get("repo", ".")
        queue = _read_queue(path, queue_repo)
        idx = None
        prop: Optional[Dict[str, Any]] = None
        for i, candidate in enumerate(queue["proposals"]):
            if isinstance(candidate, dict) and candidate.get("id") == proposal_id:
                idx = i
                prop = candidate
                break
        if prop is None or idx is None:
            raise ProposalNotFound(f"no proposal with id {proposal_id}")
        if prop.get("status") != "pending":
            raise RepoBrainError(
                f"proposal {proposal_id} is not pending (status={prop.get('status')})"
            )

        repo_path = repo if repo is not None else prop.get("repo")
        if not repo_path:
            raise RepoBrainError("proposal has no repository path")
        repo_root = Path(canonical_repo_path(repo_path))

        # Scan everything that can reach the shared record before touching .kiban/mem.
        scan_parts = [
            str(prop.get("text", "")),
            str(prop.get("key", "")),
            str(prop.get("scope", "")),
            str(prop.get("reason", "")),
        ]
        scan_parts.extend(str(e) for e in prop.get("ents", []))
        for cite in prop.get("cites", []):
            if isinstance(cite, Mapping):
                scan_parts.extend([str(cite.get("path", "")), str(cite.get("symbol", ""))])
        for req in prop.get("requires", []):
            if isinstance(req, Mapping):
                scan_parts.extend([str(req.get("provider", "")), str(req.get("credential", ""))])
        findings = scan_secret_findings("\n".join(scan_parts), secret_scanner)
        if findings:
            # Drop every user-supplied field so the rejected secret is not kept in the queue.
            kept = {
                "id": prop.get("id"),
                "status": "rejected",
                "created_at": prop.get("created_at"),
                "repo": prop.get("repo"),
                "reject_reason": findings,
                "rejected_at": int(time.time() * 1000),
                "text": "",
            }
            prop.clear()
            prop.update(kept)
            _write_queue(path, queue)
            raise SecretRejected(findings)

        cites = copy.deepcopy(prop.get("cites", []))
        resolved_cites: List[Dict[str, str]] = []
        for cite in cites:
            rel = str(cite.get("path", ""))
            pure = Path(rel)
            if not rel or pure.is_absolute() or ".." in pure.parts:
                raise CitationError("file_missing", cite)
            check = check_citation(cite, repo_root)
            if check["status"] != "fresh":
                raise CitationError(check["status"], cite)
            resolved_cites.append(
                {
                    "path": rel,
                    "symbol": str(cite.get("symbol")),
                    "digest": str(check["actual"]),
                }
            )

        record: Dict[str, Any] = {
            "v": SCHEMA_VERSION,
            "id": secrets.token_hex(16),
            "op": "put",
            "scope": str(prop["scope"]),
            "key": str(prop["key"]),
            "text": str(prop["text"]),
            "ents": list(prop.get("ents", [])),
            "t": int(time.time() * 1000),
        }
        if resolved_cites:
            record["cites"] = resolved_cites
        if prop.get("sup"):
            record["sup"] = list(prop["sup"])
        if prop.get("requires"):
            record["requires"] = list(prop["requires"])
        validate_record(record)
        dest = write_record(repo_root, record)
        digest = record_hash(record)

        prop["status"] = "accepted"
        prop["accepted_at"] = int(time.time() * 1000)
        prop["record_id"] = record["id"]
        prop["record_hash"] = digest
        prop["record_path"] = dest.relative_to(repo_root).as_posix()
        _write_queue(path, queue)

        result = copy.deepcopy(record)
        result.update(
            {
                "record": copy.deepcopy(record),
                "path": str(dest),
                "hash": digest,
                "proposal_id": proposal_id,
                "proposal": copy.deepcopy(prop),
            }
        )
        return result


def reject_proposal(
    proposal_id: str,
    *,
    reason: str = "rejected by reviewer",
    repo: Any = None,
    queue_dir: Any = None,
) -> Dict[str, Any]:
    """Reject a pending proposal and wipe its text from the local queue."""
    if repo is not None:
        path = proposals_path(repo, queue_dir)
    else:
        path = _locate_queue(proposal_id, queue_dir)[0]

    with _queue_lock(path):
        queue_repo = repo if repo is not None else _read_queue(path, path.parent).get("repo", ".")
        queue = _read_queue(path, queue_repo)
        prop: Optional[Dict[str, Any]] = None
        for candidate in queue["proposals"]:
            if isinstance(candidate, dict) and candidate.get("id") == proposal_id:
                prop = candidate
                break
        if prop is None:
            raise ProposalNotFound(f"no proposal with id {proposal_id}")
        if prop.get("status") != "pending":
            raise RepoBrainError(
                f"proposal {proposal_id} is not pending (status={prop.get('status')})"
            )
        kept = {
            "id": prop.get("id"),
            "status": "rejected",
            "created_at": prop.get("created_at"),
            "repo": prop.get("repo"),
            "reject_reason": [reason] if reason else ["rejected"],
            "rejected_at": int(time.time() * 1000),
            "text": "",
        }
        prop.clear()
        prop.update(kept)
        _write_queue(path, queue)
        return copy.deepcopy(prop)


def unshare_fact(
    repo: Any,
    scope: str,
    target_ids: Iterable[str] | str,
) -> Dict[str, Any]:
    """Write an add-only op='del' retraction record for one or more fact ids."""
    if isinstance(target_ids, str):
        targets = [target_ids]
    else:
        targets = list(target_ids)
    if not targets:
        raise ValidationError("target_ids must contain at least one record id")
    record: Dict[str, Any] = {
        "v": SCHEMA_VERSION,
        "id": secrets.token_hex(16),
        "op": "del",
        "scope": scope,
        "of": targets,
    }
    validate_record(record)
    root = Path(canonical_repo_path(repo))
    dest = write_record(root, record)
    result = copy.deepcopy(record)
    result.update(
        {
            "record": copy.deepcopy(record),
            "path": str(dest),
            "hash": record_hash(record),
            "notice": UNSHARE_NOTICE,
        }
    )
    return result


# CI gate


def check_repo(repo: Any, secret_scanner: Any = None) -> Dict[str, Any]:
    """Inspect all shared records: errors fail CI, warnings are printed but exit 0."""
    root = Path(canonical_repo_path(repo))
    mem_root = root / MEM_RELATIVE
    errors: List[str] = []
    warnings: List[str] = []
    records: List[Dict[str, Any]] = []
    files: List[Path] = []
    if mem_root.is_dir():
        files = sorted(p for p in mem_root.rglob("*.json") if p.is_file())

    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            raw_bytes = path.read_bytes()
            raw_text = raw_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: cannot read UTF-8 JSON: {exc}")
            continue

        file_ok = True
        findings = scan_secret_findings(raw_text, secret_scanner)
        if findings:
            errors.append(f"{rel}: detected secret ({', '.join(findings)})")
            file_ok = False

        try:
            record = json.loads(raw_text)
        except ValueError as exc:
            errors.append(f"{rel}: invalid JSON: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{rel}: invalid schema: record must be a JSON object")
            continue
        try:
            validate_record(record)
        except ValidationError as exc:
            errors.append(f"{rel}: invalid schema: {exc}")
            continue

        rel_from_mem = path.relative_to(mem_root)
        parts = rel_from_mem.parts
        expected_dir = sanitize_scope(record["scope"])
        if len(parts) != 2 or parts[0] != expected_dir:
            errors.append(
                f"{rel}: scope/directory mismatch: scope {record['scope']!r} expects "
                f"{expected_dir}/, found {'/'.join(parts[:-1]) or '.'}"
            )
            file_ok = False

        expected_hash = record_hash(record)
        if not _HASH_RE.match(path.stem) or path.stem != expected_hash:
            errors.append(
                f"{rel}: filename hash mismatch: expected {expected_hash}.json"
            )
            file_ok = False

        if file_ok:
            records.append(record)

    resolved = resolve_records(records)
    for (scope, key), heads in sorted(resolved["groups"].items()):
        if len(heads) > 1:
            ids = ", ".join(sorted(h["id"] for h in heads))
            warnings.append(f"competing heads for ({scope}, {key}): {ids}")

    for record in resolved["current"]:
        if record.get("op") != "put":
            continue
        for cite in record.get("cites", []):
            result = check_citation(cite, root)
            if result["status"] != "fresh":
                warnings.append(
                    f"citation {cite.get('path')}#{cite.get('symbol')} for "
                    f"{record['scope']}/{record['key']}: {result['status']}"
                )

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "files": len(files),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check a repository's shared Kiban memory")
    parser.add_argument("repo", nargs="?", default=".")
    args = parser.parse_args(argv)
    report = check_repo(args.repo)
    for warning in report["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    for error in report["errors"]:
        print(f"error: {error}", file=sys.stderr)
    if not report["errors"]:
        print(f"ok: {report['files']} shared record(s) checked, {len(report['warnings'])} warning(s)")
    return 1 if report["errors"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""What the clients of a host did, in `activity.log` next to the store.

One JSON object per line, for a person or a program that watches the store. It is no part of the
store: not in the log that recovery reads, and not in `.kbn` archives. Losing it loses no memory.

There is no text of any memory in it, and nothing made from a secret, not even a hash. The methods
below are the only way to write to it. They take no text except the names of clients and branches,
which the caller has to put through the secret guard first.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional

from .sessions import CURRENT, MAX_LABEL, UNKNOWN, clean_text

ACTIVITY = "activity.log"
MAX_BYTES = 1 << 20
KEPT = 2  # Older files, as `activity.log.1` and so on.
MAX_DAYS = 366
MAX_RECENT = 500

FIELDS = frozenset({"content", "scope", "fact_key", "source", "entities", "name"})
RULES = frozenset({"prefix", "pem", "url", "env", "entropy", "known"})
TAINTED = frozenset({"untrusted_external", "tainted_session"})
_TRUST = TAINTED | {"verified_agent"}
_MEMORY_ID = re.compile(r"[0-9a-f]{32}")

COUNTS = (
    "writes",  # All of them, also those on branches.
    "branch_writes",
    "tainted_writes",  # With a trust tier below `verified_agent`, wherever they went.
    "quarantined_writes",  # The tainted ones that went to a branch, and not to main.
    "redactions",
    "rejections",
    "forks",
    "merges",
    "discards",
)


class ActivityLog:
    """Any number of threads can use one. Nothing here raises: a full disk must not fail a write
    that the store has already carried out."""

    def __init__(
        self, directory: str, host_session_id: str, max_bytes: int = MAX_BYTES, kept: int = KEPT
    ) -> None:
        self.path = os.path.join(directory, ACTIVITY)
        self.host_session_id = host_session_id
        self.max_bytes, self.kept = max_bytes, kept
        self._lock = threading.Lock()
        self._fd: Optional[int] = None
        self._size = 0
        self._complained = False
        self._days: Dict[str, Dict[str, int]] = {}
        self._recent: "deque[Dict[str, Any]]" = deque(maxlen=MAX_RECENT)
        for path in [f"{self.path}.{n}" for n in range(kept, 0, -1)] + [self.path]:
            self._load(path)

    # What gets logged

    def write(
        self,
        memory_id: str,
        agent_id: int,
        branch_id: Optional[int] = None,
        trust: Optional[str] = None,
    ) -> None:
        entry: Dict[str, Any] = {"memory_id": _id(memory_id), "agent_id": int(agent_id)}
        if branch_id is not None:
            entry["branch_id"] = int(branch_id)
        if trust in _TRUST:
            entry["trust"] = trust
        self._append("write", entry)

    def guard(self, field: str, rule: str, action: str, memory_id: Optional[str] = None) -> None:
        """`action` is "redact" or "reject". A rejected write has no memory."""
        assert field in FIELDS and rule in RULES and action in ("redact", "reject")
        self._append(
            "guard",
            {
                "field": field,
                "rule": rule,
                "action": action,
                "memory_id": None if memory_id is None else _id(memory_id),
            },
        )

    def fork(self, branch_id: int, agent_id: int, clean_name: Optional[str]) -> None:
        """`clean_name` is `None` if the secret guard found something in it. Not even its marker
        goes in here, as that is made from the secret."""
        name = None if clean_name is None else clean_text(clean_name)[:MAX_LABEL]
        self._append("fork", {"branch_id": int(branch_id), "agent_id": int(agent_id), "name": name})

    def merge(self, branch_id: int, outcome: Dict[str, Any]) -> None:
        counts = ("keys_applied", "keys_superseded", "tombstones_applied")
        self._append("merge", {"branch_id": int(branch_id), **{k: int(outcome[k]) for k in counts}})

    def discard(self, branch_id: int) -> None:
        self._append("discard", {"branch_id": int(branch_id)})

    # What there is

    def summary(self, recent: int = 50) -> Dict[str, Any]:
        """Counts for each day in UTC, and the last entries, newest first."""
        with self._lock:
            days = {day: dict(counts) for day, counts in sorted(self._days.items())}
            entries: List[Dict[str, Any]] = list(self._recent)
        entries.reverse()
        return {"days": days, "recent": entries[: max(0, recent)]}

    def close(self) -> None:
        with self._lock:
            self._close()

    # The file

    def _append(self, event: str, fields: Dict[str, Any]) -> None:
        session = CURRENT.get()
        entry = {
            "ts": round(time.time(), 3),
            "event": event,
            "host_session_id": self.host_session_id,
            "connection": session.connection if session else 0,
            "client": session.name if session else UNKNOWN,
            **fields,
        }
        line = json.dumps(entry, separators=(",", ":")).encode() + b"\n"
        with self._lock:
            self._count(entry)
            try:
                if self._fd is None:
                    self._open()
                if self._size and self._size + len(line) > self.max_bytes:
                    self._rotate()
                assert self._fd is not None
                self._size += os.write(self._fd, line)
            except OSError as e:
                self._close()  # The next entry tries again.
                if not self._complained:
                    self._complained = True
                    print(f"kiban-omega: cannot write {self.path}: {e}", file=sys.stderr)

    def _open(self) -> None:
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW
        self._fd = os.open(self.path, flags, 0o600)
        os.fchmod(self._fd, 0o600)  # Also if it was there already.
        self._size = os.fstat(self._fd).st_size
        # A line that a crash or a full disk cut short stays by itself.
        if self._size and os.pread(self._fd, 1, self._size - 1) != b"\n":
            self._size += os.write(self._fd, b"\n")

    def _close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _rotate(self) -> None:
        self._close()
        for n in range(self.kept, 0, -1):
            with contextlib.suppress(FileNotFoundError):
                os.replace(self.path if n == 1 else f"{self.path}.{n - 1}", f"{self.path}.{n}")
        if not self.kept:
            os.unlink(self.path)
        self._open()

    def _load(self, path: str) -> None:
        with contextlib.suppress(OSError), open(path, "rb") as file:
            for line in file:
                # Anybody could have written to this file, so nothing about a line is certain.
                with contextlib.suppress(ValueError, TypeError, OverflowError, OSError, RecursionError):
                    entry = json.loads(line)
                    if isinstance(entry, dict):
                        self._count(entry)

    def _count(self, entry: Dict[str, Any]) -> None:
        day = time.strftime("%Y-%m-%d", time.gmtime(entry["ts"])) if "ts" in entry else ""
        event = entry.get("event")
        counted = {
            "write": ["writes"],
            "guard": ["redactions" if entry.get("action") == "redact" else "rejections"],
            "fork": ["forks"],
            "merge": ["merges"],
            "discard": ["discards"],
        }.get(event if isinstance(event, str) else "")
        if not day or counted is None:
            return
        if event == "write":
            on_branch, tainted = "branch_id" in entry, entry.get("trust") in tuple(TAINTED)
            counted += ["branch_writes"] * on_branch
            counted += ["tainted_writes"] * tainted
            counted += ["quarantined_writes"] * (on_branch and tainted)
        counts = self._days.setdefault(day, dict.fromkeys(COUNTS, 0))
        for name in counted:
            counts[name] += 1
        while len(self._days) > MAX_DAYS:
            del self._days[min(self._days)]
        self._recent.append(entry)


def _id(memory_id: str) -> str:
    assert _MEMORY_ID.fullmatch(memory_id), "not a memory id"
    return memory_id

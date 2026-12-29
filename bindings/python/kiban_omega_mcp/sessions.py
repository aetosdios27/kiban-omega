"""Who is connected to a shared host. Every connection has a `Session` of its own."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from contextvars import ContextVar
from typing import Any, Callable, Dict, List, Optional

UNKNOWN = "unknown"
MAX_LABEL = 64
MAX_LOOK = 1024  # Of a label, however long it is.

# A server sends this when it finds a new host in the middle of a session, whose `initialize` went
# to the one before. It is a notification, so a host that does not know it ignores it.
CLIENT_NOTICE = "notifications/kiban/client"

# CSI, then the strings up to their end (OSC, DCS, SOS, PM, APC), then other escapes. Each as ESC
# with a character or as a single C1 character.
_ESCAPES = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]?"
    r"|(?:\x1b[\]PX^_]|[\x90\x98\x9d-\x9f]).*?(?:\x07|\x9c|\x1b\\|\Z)"
    r"|\x1b[ -/]*[0-~]?",
    re.DOTALL,
)


def clean_text(value: Any) -> str:
    """One line without terminal escapes, control characters and invisible ones. Not capped."""
    if not isinstance(value, str):
        return ""
    text = _ESCAPES.sub("", value[:MAX_LOOK])
    kept = []
    for c in text:
        category = unicodedata.category(c)
        if category in ("Cc", "Zl", "Zp"):
            kept.append(" ")
        elif not category.startswith("C"):  # Bidi and zero-width characters, lone surrogates.
            kept.append(c)
    return " ".join("".join(kept).split())


class Session:
    """One connection. Never shared, so one client cannot be taken for another."""

    __slots__ = ("connection", "name", "version", "connected_at", "last_request_at")

    def __init__(self, connection: int = 0) -> None:
        self.connection = connection
        self.name = UNKNOWN
        self.version: Optional[str] = None
        self.connected_at = time.time()
        self.last_request_at: Optional[float] = None

    def identify(self, info: Any, is_clean: Callable[[str], bool]) -> None:
        """Takes over the `clientInfo` of an `initialize`. The client says who it is, and nothing
        checks that. A label with a secret in it is as good as none."""
        info = info if isinstance(info, dict) else {}

        def label(key: str) -> Optional[str]:
            text = clean_text(info.get(key))
            # First the whole of it: a secret that is cut short may not look like one.
            return text[:MAX_LABEL].rstrip() if text and is_clean(text) else None

        self.name = label("name") or UNKNOWN
        self.version = label("version")

    def describe(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}


# Each connection has a thread, and each thread its own value of this.
CURRENT: ContextVar[Optional[Session]] = ContextVar("kiban_session", default=None)


class Roster:
    """The open connections."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[int, Session] = {}
        self._last = 0

    def join(self) -> Session:
        with self._lock:
            self._last += 1
            session = self._sessions[self._last] = Session(self._last)
            return session

    def leave(self, session: Session) -> None:
        with self._lock:
            self._sessions.pop(session.connection, None)

    def describe(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [session.describe() for session in self._sessions.values()]

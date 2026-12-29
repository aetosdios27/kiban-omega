"""Embeddings from an Ollama server, which runs on this machine unless told otherwise."""

from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Any, Dict, List, Optional

TIMEOUT_SECS = 20.0  # The first request loads the model.
RETRY_SECS = 30.0
KEEP_ALIVE = "1h"  # Ollama itself unloads a model after 5 minutes, and then has to load it again.
AUTO_MODEL = "nomic-embed-text"
AUTO_URL = "http://127.0.0.1:11434"
PROBE_TIMEOUT_SECS = 0.2  # Never hold up startup when Ollama is absent or slow.

# What models want in front of a (stored text, query) to tell them apart.
PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}

_HEADERS = {"Content-Type": "application/json", "Connection": "keep-alive"}


def _has_local_nomic(timeout: float = PROBE_TIMEOUT_SECS) -> bool:
    """Whether local Ollama answers quickly and has nomic-embed-text. Never raises."""
    import http.client

    deadline = time.monotonic() + timeout
    conn: Any = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)

        def arm() -> None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("probe deadline")
            if conn.sock is not None:
                conn.sock.settimeout(remaining)

        conn.connect()
        arm()
        conn.request("GET", "/api/tags", headers={"Connection": "close"})
        arm()
        resp = conn.getresponse()
        arm()
        raw = resp.read()
        if resp.status != 200:
            return False
    except (OSError, TimeoutError, ValueError, http.client.HTTPException):
        return False
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
    try:
        data: Any = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return False
    for item in models:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model") or ""
        if isinstance(name, str) and name.split(":", 1)[0] == AUTO_MODEL:
            return True
    return False


class Embedder:
    """Any number of threads can use one at the same time."""

    def __init__(
        self, model: str, url: str = "http://127.0.0.1:11434", keep_alive: str = KEEP_ALIVE
    ) -> None:
        """`keep_alive` is how long Ollama keeps the model loaded after a request, like "30m", or
        a number of seconds. With "" or "0" the requests do not say, and Ollama decides."""
        import http.client
        import urllib.parse

        self.model, self.url = model, url.rstrip("/")
        self.prefixes = PREFIXES.get(model.split(":")[0], ("", ""))
        # What went wrong last. It stays when a later request works: another thread may be about
        # to tell why its own did not.
        self.problem: Optional[str] = None
        keep_alive = keep_alive.strip()
        self._options: Dict[str, Any] = {"model": model}
        if keep_alive not in ("", "0"):
            # Ollama takes a number, or a string with a unit, but not a number in a string.
            try:
                self._options["keep_alive"] = int(keep_alive)
            except ValueError:
                self._options["keep_alive"] = keep_alive
        self._retry_at = 0.0

        parsed = urllib.parse.urlsplit(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"unsupported embedder URL: {self.url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        self._path = f"{base_path}/api/embed"
        self._http_client = http.client
        # Open direct connections (no proxy: the texts are private) that no request is using. Each
        # request has one to itself, so a slow one holds up no other.
        self._idle: List[Any] = []

    @classmethod
    def from_env(cls) -> Optional["Embedder"]:
        model = os.environ.get("KIBAN_OMEGA_EMBED_MODEL") or os.environ.get("KIBAN_EMBED_MODEL") or ""
        url = os.environ.get("KIBAN_OMEGA_EMBED_URL") or os.environ.get("KIBAN_EMBED_URL") or ""
        keep_alive = os.environ.get("KIBAN_OMEGA_OLLAMA_KEEP_ALIVE", KEEP_ALIVE)
        if model:
            embedder = {"keep_alive": keep_alive}
            return cls(model, url, **embedder) if url else cls(model, **embedder)
        disable = os.environ.get("KIBAN_EMBED_DISABLE", "").strip().lower()
        if disable in ("1", "true", "yes", "on"):
            return None
        if url:
            # Explicitly configured endpoint: leave model choice to the caller.
            return None
        if _has_local_nomic():
            return cls(AUTO_MODEL, keep_alive=keep_alive)
        return None

    def close(self) -> None:
        """Closes the connections that are not in use."""
        while self._idle:
            self._idle.pop().close()

    def _new_conn(self) -> Any:
        hc = self._http_client
        if self._scheme == "https":
            return hc.HTTPSConnection(self._host, self._port, timeout=TIMEOUT_SECS)
        return hc.HTTPConnection(self._host, self._port, timeout=TIMEOUT_SECS)

    def _post(self, body: bytes) -> bytes:
        hc = self._http_client
        try:
            conn, reused = self._idle.pop(), True
        except IndexError:
            conn, reused = self._new_conn(), False
        try:
            try:
                conn.request("POST", self._path, body=body, headers=_HEADERS)
                resp = conn.getresponse()
            except (hc.RemoteDisconnected, hc.BadStatusLine, BrokenPipeError, ConnectionResetError):
                conn.close()
                if not reused:
                    raise
                # Stale keep-alive socket closed by server; reconnect once cleanly.
                conn = self._new_conn()
                conn.request("POST", self._path, body=body, headers=_HEADERS)
                resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise OSError(f"HTTP {resp.status}")
        except BaseException:
            conn.close()
            raise
        if resp.will_close:
            conn.close()
        else:
            self._idle.append(conn)
        return raw

    def query(self, text: str) -> Optional[List[float]]:
        got = self._embed([self.prefixes[1] + text])
        return got[0] if got else None

    def texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        """One embedding for each text. `None` if there is a `problem`, which is then left alone
        for a while so that not every call has to wait for it."""
        return self._embed([self.prefixes[0] + t for t in texts])

    def _embed(self, texts: List[str]) -> Optional[List[List[float]]]:
        if time.monotonic() < self._retry_at:
            return None
        body = json.dumps({**self._options, "input": texts}, separators=(",", ":")).encode()
        try:
            raw = self._post(body)
            embeddings = json.loads(raw)["embeddings"]
            got = [[float(x) for x in e] for e in embeddings]
            if len(got) != len(texts) or not got[0] or any(len(e) != len(got[0]) for e in got):
                raise ValueError("unexpected reply")
        except (OSError, self._http_client.HTTPException, ValueError, KeyError, TypeError) as e:
            self.problem = f"no embeddings from {self.model} at {self.url}: {e}"
            self._retry_at = time.monotonic() + RETRY_SECS
            return None
        return got

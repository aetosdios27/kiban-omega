"""Embeddings from an Ollama server, which runs on this machine unless told otherwise."""

from __future__ import annotations

import json
import os
import time
from typing import Any, List, Optional

TIMEOUT_SECS = 20.0  # The first request loads the model.
RETRY_SECS = 30.0

# What models want in front of a (stored text, query) to tell them apart.
PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}

_HEADERS = {"Content-Type": "application/json", "Connection": "keep-alive"}


class Embedder:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434") -> None:
        import http.client
        import urllib.parse

        self.model, self.url = model, url.rstrip("/")
        self.prefixes = PREFIXES.get(model.split(":")[0], ("", ""))
        self.problem: Optional[str] = None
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
        # Persistent direct connection (no proxy: the texts are private).
        self._conn: Optional[Any] = None

    @classmethod
    def from_env(cls) -> Optional["Embedder"]:
        model = os.environ.get("KIBAN_OMEGA_EMBED_MODEL", "")
        url = os.environ.get("KIBAN_OMEGA_EMBED_URL", "")
        return (cls(model, url) if url else cls(model)) if model else None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def _new_conn(self) -> Any:
        hc = self._http_client
        if self._scheme == "https":
            return hc.HTTPSConnection(self._host, self._port, timeout=TIMEOUT_SECS)
        return hc.HTTPConnection(self._host, self._port, timeout=TIMEOUT_SECS)

    def _post(self, body: bytes) -> bytes:
        hc = self._http_client
        reused = self._conn is not None
        conn = self._conn if reused else self._new_conn()
        self._conn = conn
        try:
            conn.request("POST", self._path, body=body, headers=_HEADERS)
            resp = conn.getresponse()
        except (hc.RemoteDisconnected, hc.BadStatusLine, BrokenPipeError, ConnectionResetError):
            self.close()
            if not reused:
                raise
            # Stale keep-alive socket closed by server; reconnect once cleanly.
            conn = self._new_conn()
            self._conn = conn
            conn.request("POST", self._path, body=body, headers=_HEADERS)
            resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
        if resp.will_close:
            self.close()
        if status != 200:
            raise OSError(f"HTTP {status}")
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
        body = json.dumps({"model": self.model, "input": texts}, separators=(",", ":")).encode()
        try:
            raw = self._post(body)
            embeddings = json.loads(raw)["embeddings"]
            got = [[float(x) for x in e] for e in embeddings]
            if len(got) != len(texts) or not got[0] or any(len(e) != len(got[0]) for e in got):
                raise ValueError("unexpected reply")
        except (OSError, self._http_client.HTTPException, ValueError, KeyError, TypeError) as e:
            self.close()
            self.problem = f"no embeddings from {self.model} at {self.url}: {e}"
            self._retry_at = time.monotonic() + RETRY_SECS
            return None
        self.problem = None
        return got

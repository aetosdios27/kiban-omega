"""Embeddings from an Ollama server, which runs on this machine unless told otherwise."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import List, Optional

TIMEOUT_SECS = 20.0  # The first request loads the model.
RETRY_SECS = 30.0

# What models want in front of a (stored text, query) to tell them apart.
PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}


class Embedder:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434") -> None:
        self.model, self.url = model, url.rstrip("/")
        self.prefixes = PREFIXES.get(model.split(":")[0], ("", ""))
        self.problem: Optional[str] = None
        self._retry_at = 0.0
        # No proxy: the texts are private.
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def from_env(cls) -> Optional["Embedder"]:
        model = os.environ.get("KIBAN_OMEGA_EMBED_MODEL", "")
        url = os.environ.get("KIBAN_OMEGA_EMBED_URL", "")
        return (cls(model, url) if url else cls(model)) if model else None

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
        body = json.dumps({"model": self.model, "input": texts}).encode()
        req = urllib.request.Request(
            f"{self.url}/api/embed", body, {"Content-Type": "application/json"}
        )
        try:
            with self._http.open(req, timeout=TIMEOUT_SECS) as resp:
                got = [[float(x) for x in e] for e in json.load(resp)["embeddings"]]
            if len(got) != len(texts) or not got[0] or any(len(e) != len(got[0]) for e in got):
                raise ValueError("unexpected reply")
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.problem = f"no embeddings from {self.model} at {self.url}: {e}"
            self._retry_at = time.monotonic() + RETRY_SECS
            if isinstance(e, urllib.error.HTTPError):
                e.close()
            return None
        self.problem = None
        return got

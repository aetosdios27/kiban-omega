"""A second socket of the shared host, for programs that watch the store.

Only one process can have a store open, and that is the host. So `kiban ui` and others ask it. They
can only read, and what is here is no tool that a model gets to see. Requests do not wait for those
of the agents, nor the other way round, except inside the store for as long as it takes to read.

The host greets with `GREETING`. Then every line is a JSON-RPC 2.0 request and gets one line back:

- `status`: the host, how it guards and signs, and the storage statistics
- `clients`: the open connections and what each client calls itself
- `branches` (`agent_id`, optional): the live branches. Without an agent, of all that forked here
- `diff` (`branch_id`): what a branch would change, with both sides
- `blame` (`memory_id`, `agent_id`): a memory with its provenance and entities
- `activity` (`recent`): counts for each day and the last entries of `activity.log`
- `search` (`query`, `agent_id`, `k`, optional `as_of_valid`/`as_of_tx`): lexical/time-travel search
- `fact_history` (`fact_key`, `agent_id`): every version of a fact, newest first
- `stats`: storage statistics
- `forget` (`memory_ids`, `agent_id`): delete memory ids and purge their bytes from disk
- `forget_fact` (`fact_key`, `agent_id`): erase every version of a fact from disk

While somebody is connected, the host stays.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import socket
import threading
import time
import traceback
from typing import Any, Callable, ContextManager, Dict, List, Optional

from kiban_omega import KibanOmega, KibanOmegaError, MemoryId

from .activity import MAX_RECENT, ActivityLog
from .sessions import Roster

INSPECT_SOCKET = "inspect.sock"
GREETING = b"kiban-omega-inspect 1\n"
MAX_REQUEST = 64 * 1024
MAX_CONNECTIONS = 16
MAX_FORGET_IDS = 1000
CALL_TIMEOUT_SECS = 10.0
NOT_FOUND = -32001


class _BadParams(Exception):
    pass


class Inspector:
    """Answers the requests. Knows nothing of sockets."""

    def __init__(
        self,
        db: KibanOmega,
        branches: Dict[int, Dict[str, Any]],
        roster: Roster,
        activity: ActivityLog,
        info: Dict[str, Any],
        write_guard: Callable[[], ContextManager[Any]] = contextlib.nullcontext,
    ) -> None:
        """`branches` has what the host knows of each live branch, and it may change any time."""
        self.db, self.branches, self.roster, self.activity = db, branches, roster, activity
        self.info = info
        self.write_guard = write_guard
        self.methods: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "status": self._status,
            "clients": lambda _: {"clients": roster.describe()},
            "branches": self._branches,
            "diff": lambda params: self.db.diff_memory_branch_detailed(_int(params, "branch_id", 2**64)),
            "blame": self._blame,
            "activity": lambda params: {
                "host_session_id": activity.host_session_id,
                **activity.summary(_int(params, "recent", MAX_RECENT + 1, 50)),
            },
            "search": self._search,
            "fact_history": self._fact_history,
            "stats": lambda _: self.db.stats(),
            "forget": self._forget,
            "forget_fact": self._forget_fact,
        }

    def answer(self, line: bytes) -> bytes:
        req_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or not isinstance(req.get("method"), str):
                reply = _error(-32600, "Invalid request")
            else:
                req_id, params = req.get("id"), req.get("params") or {}
                method = self.methods.get(req["method"])
                if method is None:
                    reply = _error(-32601, "Unknown method")
                elif not isinstance(params, dict):
                    reply = _error(-32602, "params must be an object")
                else:
                    reply = {"result": method(params)}
        except _BadParams as e:
            reply = _error(-32602, str(e))
        except KeyError:
            reply = _error(NOT_FOUND, "Not found")
        except KibanOmegaError as e:
            reply = _error(-32603, str(e))
        except (ValueError, RecursionError):
            reply = _error(-32700, "Parse error")
        except Exception as e:  # A bug here must not take the agents' sessions down.
            traceback.print_exc()
            reply = _error(-32603, f"Internal error: {type(e).__name__}")
        return json.dumps({"jsonrpc": "2.0", "id": req_id, **reply}, separators=(",", ":")).encode()

    def _status(self, _: Dict[str, Any]) -> Dict[str, Any]:
        return {**self.info, "now": time.time(), "stats": self.db.stats()}

    def _branches(self, params: Dict[str, Any]) -> Dict[str, Any]:
        known = dict(self.branches)
        if "agent_id" in params:
            agents = [_int(params, "agent_id", 2**32)]
        else:
            agents = sorted({b["agent_id"] for b in known.values()})
        found: List[Dict[str, Any]] = []
        for agent_id in agents:
            for branch in self.db.list_memory_branches(agent_id):
                more = known.get(branch["branch_id"], {})
                found.append(
                    {**branch, "client": more.get("client"), "forked_at": more.get("forked_at")}
                )
        return {"host_session_id": self.activity.host_session_id, "branches": found}

    def _blame(self, params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            memory_id = MemoryId.from_hex(str(params.get("memory_id")))
        except ValueError:
            raise _BadParams("memory_id must be 32 hex digits") from None
        report = self.db.blame_memory(_int(params, "agent_id", 2**32, 0), memory_id)
        if report is None:
            raise KeyError(memory_id)
        return report

    def _search(self, params: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _int(params, "agent_id", 2**32, 0)
        query = _string(params, "query", allow_empty=True)
        k = _int(params, "k", 1001, 10)
        if k <= 0:
            raise _BadParams("k must be between 1 and 1000")
        as_of_valid = _finite_or_none(params, "as_of_valid")
        as_of_tx = _finite_or_none(params, "as_of_tx")
        hits = self.db.search_cognitive(
            agent_id,
            query,
            k=k,
            as_of_valid=as_of_valid,
            as_of_tx=as_of_tx,
        )
        rows = []
        for hit in hits:
            raw = self.db.get_id(hit["memory_id"])
            rows.append(
                {
                    "memory_id": hit["memory_id"].to_hex(),
                    "score": round(hit["score"], 4),
                    "superseded": hit["superseded"],
                    "content": None if raw is None else raw.decode("utf-8", errors="replace"),
                }
            )
        return {"hits": rows}

    def _fact_history(self, params: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _int(params, "agent_id", 2**32, 0)
        fact_key = _fact_key(params)
        return {"fact_key": fact_key, "versions": self.db.fact_history(agent_id, fact_key)}

    def _forget(self, params: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _int(params, "agent_id", 2**32, 0)
        raw_ids = params.get("memory_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise _BadParams("memory_ids must be a non-empty list")
        if len(raw_ids) > MAX_FORGET_IDS:
            raise _BadParams(f"memory_ids must have at most {MAX_FORGET_IDS} entries")
        ids: List[MemoryId] = []
        for raw in raw_ids:
            if not isinstance(raw, str) or "\0" in raw:
                raise _BadParams("memory_ids must be 32 hex digit strings")
            try:
                ids.append(MemoryId.from_hex(raw))
            except ValueError:
                raise _BadParams("memory_ids must be 32 hex digit strings") from None
        forgotten, not_found = [], []
        with self.write_guard():
            for mem_id in ids:
                if self.db.delete_memory(agent_id, mem_id) is None:
                    not_found.append(mem_id.to_hex())
                else:
                    forgotten.append(mem_id.to_hex())
            self.db.purge_deleted()
            self.db.sync_all()
        return {"forgotten": forgotten, "not_found": not_found}

    def _forget_fact(self, params: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _int(params, "agent_id", 2**32, 0)
        fact_key = _fact_key(params)
        with self.write_guard():
            deleted = self.db.forget_fact(agent_id, fact_key)
            self.db.sync_all()
        return {"fact_key": fact_key, "deleted": [mid.to_hex() for mid in deleted]}


def _int(params: Dict[str, Any], name: str, end: int, default: Optional[int] = None) -> int:
    value = params.get(name, default)
    if type(value) is not int or not 0 <= value < end:
        raise _BadParams(f"{name} must be an integer from 0 to {end - 1}")
    return value


def _string(params: Dict[str, Any], name: str, *, allow_empty: bool = False) -> str:
    value = params.get(name)
    if not isinstance(value, str) or "\0" in value:
        raise _BadParams(f"{name} must be a string without NUL bytes")
    if not allow_empty and not value.strip():
        raise _BadParams(f"{name} must be a non-empty string")
    return value


def _fact_key(params: Dict[str, Any]) -> str:
    return _string(params, "fact_key").strip()


def _finite_or_none(params: Dict[str, Any], name: str) -> Optional[float]:
    value = params.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _BadParams(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise _BadParams(f"{name} must be a finite number")
    return number


def _error(code: int, message: str) -> Dict[str, Any]:
    return {"error": {"code": code, "message": message}}


class InspectionServer:
    """Has a thread for each connection, at most `MAX_CONNECTIONS`. Close before the store."""

    def __init__(
        self,
        inspector: Inspector,
        directory: str,
        socket_path: Callable[..., ContextManager[str]],
        max_connections: int = MAX_CONNECTIONS,
    ) -> None:
        self.inspector = inspector
        self._path = os.path.join(directory, INSPECT_SOCKET)
        self._reading = threading.Lock()  # Held by whoever uses the store.
        self._closed = False
        self._lock = threading.Lock()  # For `_conns`.
        self._conns: Dict[socket.socket, threading.Thread] = {}
        self._slots = threading.BoundedSemaphore(max_connections)
        self._listener = socket.socket(socket.AF_UNIX)
        try:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._path)  # Left by a crash: we have the store's lock.
            with socket_path(directory, INSPECT_SOCKET) as path:
                mask = os.umask(0o177)
                try:
                    self._listener.bind(path)
                finally:
                    os.umask(mask)
            self._listener.listen(16)
        except BaseException:
            self._listener.close()
            raise
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    @property
    def connections(self) -> int:
        with self._lock:
            return len(self._conns)

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                if self._closed:
                    return
                time.sleep(0.05)  # Too many open files, perhaps. That passes.
                continue
            if not self._slots.acquire(blocking=False):
                conn.close()  # Too many watchers already.
                continue
            thread = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            with self._lock:
                if self._closed:
                    conn.close()
                    self._slots.release()
                    return
                self._conns[conn] = thread
                thread.start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            with conn.makefile("rb") as requests:
                conn.sendall(GREETING)
                while line := requests.readline(MAX_REQUEST):
                    if not line.endswith(b"\n"):
                        break  # Cut off, or too long.
                    with self._reading:
                        if self._closed:
                            break
                        reply = self.inspector.answer(line)
                    conn.sendall(reply + b"\n")
        except OSError:
            pass  # The client is gone.
        finally:
            with self._lock:
                self._conns.pop(conn, None)
            conn.close()
            self._slots.release()

    def close(self) -> None:
        """Nobody here uses the store any more when this returns."""
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._path)
        with self._reading:
            self._closed = True
        with self._lock:
            conns = dict(self._conns)
            for conn in conns:
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)
        # On Linux this wakes up `accept`. Elsewhere it may stay there, which does no harm.
        with contextlib.suppress(OSError):
            self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        give_up = time.monotonic() + 0.2
        for thread in [self._thread, *conns.values()]:
            thread.join(timeout=max(0.0, give_up - time.monotonic()))


class InspectionError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class InspectionClient:
    """`with InspectionClient(directory) as host: host.call("diff", branch_id=1)`. Raises an
    `OSError` if no host has the store open."""

    def __init__(self, directory: str, timeout: float = CALL_TIMEOUT_SECS) -> None:
        from .shared import socket_path

        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be a positive finite number")
        self.timeout = float(timeout)
        self._sock = socket.socket(socket.AF_UNIX)
        self._sock.settimeout(self.timeout)
        try:
            with socket_path(directory, INSPECT_SOCKET) as path:
                self._sock.connect(path)
            self._replies = self._sock.makefile("rb")
            if self._replies.readline() != GREETING:
                raise ConnectionError("this is not a kiban-omega host, or it stops")
        except BaseException:
            self._sock.close()
            raise

    def __enter__(self) -> "InspectionClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self._replies.close()
        self._sock.close()

    def call(self, method: str, **params: Any) -> Any:
        req = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        self._sock.settimeout(self.timeout)
        try:
            self._sock.sendall(json.dumps(req).encode() + b"\n")
            line = self._replies.readline()
        except TimeoutError:
            raise TimeoutError(
                f"inspection host did not answer {method!r} within {self.timeout:g}s"
            ) from None
        if not line.endswith(b"\n"):
            raise ConnectionError("the host stopped")
        reply = json.loads(line)
        if "error" in reply:
            raise InspectionError(reply["error"]["code"], reply["error"]["message"])
        return reply["result"]

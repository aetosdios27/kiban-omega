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

While somebody is connected, the host stays.
"""

from __future__ import annotations

import contextlib
import json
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
    ) -> None:
        """`branches` has what the host knows of each live branch, and it may change any time."""
        self.db, self.branches, self.roster, self.activity = db, branches, roster, activity
        self.info = info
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


def _int(params: Dict[str, Any], name: str, end: int, default: Optional[int] = None) -> int:
    value = params.get(name, default)
    if type(value) is not int or not 0 <= value < end:
        raise _BadParams(f"{name} must be an integer from 0 to {end - 1}")
    return value


def _error(code: int, message: str) -> Dict[str, Any]:
    return {"error": {"code": code, "message": message}}


class InspectionServer:
    """Has a thread for each connection. Close it before the store."""

    def __init__(
        self, inspector: Inspector, directory: str, socket_path: Callable[..., ContextManager[str]]
    ) -> None:
        self.inspector = inspector
        self._path = os.path.join(directory, INSPECT_SOCKET)
        self._reading = threading.Lock()  # Held by whoever uses the store.
        self._closed = False
        self._lock = threading.Lock()  # For `_conns`.
        self._conns: Dict[socket.socket, threading.Thread] = {}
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
            thread = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            with self._lock:
                if self._closed:
                    conn.close()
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

    def __init__(self, directory: str) -> None:
        from .shared import socket_path

        self._sock = socket.socket(socket.AF_UNIX)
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
        self._sock.sendall(json.dumps(req).encode() + b"\n")
        line = self._replies.readline()
        if not line.endswith(b"\n"):
            raise ConnectionError("the host stopped")
        reply = json.loads(line)
        if "error" in reply:
            raise InspectionError(reply["error"]["code"], reply["error"]["message"])
        return reply["result"]

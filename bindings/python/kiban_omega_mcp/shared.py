"""One store, many clients.

Only one process may have a store open, but every session of an MCP client starts its own
server. So that process is a *host* in the background, and the servers pass their requests on
to it over a Unix socket in the store's directory. The first server starts the host. It exits
when it has had no clients for a while.

The protocol is one line per message. The host greets with a line, and then answers every line
with one, which is empty if the message gets no reply. When it stops, it says so to every client,
as the last line. A server that gets this instead of a reply takes the message to the next host.
"""

from __future__ import annotations

import contextlib
import math
import os
import socket
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO, Dict, Iterator, Optional

LOCK, SOCKET, LOG = "mcp.lock", "mcp.sock", "mcp.log"
GREETING = b"kiban-omega 1\n"
STOPPING = b"stopping\n"  # Instead of a reply: the request was not carried out.
IN_USE = 75  # Exit status of a host that found another one.
START_TIMEOUT_SECS = 60.0
RETRY_SECS = 15.0  # For a request that no host has carried out.
_POLL_MIN_SECS = 0.002
_POLL_MAX_SECS = 0.05


@contextlib.contextmanager
def _socket_path(directory: str) -> Iterator[str]:
    """A name for the socket that fits the limit of about 100 bytes, however long the path is."""
    if not sys.platform.startswith("linux"):
        with tempfile.TemporaryDirectory(prefix="kiban-") as tmp:
            os.symlink(os.path.abspath(directory), os.path.join(tmp, "d"))
            yield os.path.join(tmp, "d", SOCKET)
        return
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{SOCKET}"
    finally:
        os.close(fd)


# The host


def host(directory: str) -> int:
    """Serves the store in `directory` until nobody needs it."""
    import fcntl
    import signal
    from kiban_omega import KibanOmega
    from .embed import Embedder
    from .server import KibanOmegaMcpServer, Stopped, answer

    idle_secs = float(os.environ.get("KIBAN_OMEGA_MCP_IDLE_SECS", "10"))
    # Held until this process ends, so also while the store closes.
    lock = open(os.path.join(directory, LOCK), "a", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return IN_USE
    lock.truncate(0)
    lock.write(f"{os.getpid()}\n")
    lock.flush()
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())

    with KibanOmega(directory) as db, socket.socket(socket.AF_UNIX) as listener:
        busy = threading.Lock()  # Held by whoever uses the store, or anything below.
        clients: Dict[socket.socket, threading.Thread] = {}
        # Held from when a request has been carried out until its reply is sent.
        replying: Dict[socket.socket, threading.Lock] = {}
        closed = False

        @contextlib.contextmanager
        def aside() -> Iterator[None]:
            """Lets the other sessions use the store for as long as this one does not."""
            busy.release()
            try:
                yield
            finally:
                busy.acquire()
                if closed:
                    raise Stopped

        srv = KibanOmegaMcpServer(db, Embedder.from_env(), aside)

        def serve(conn: socket.socket, turn: threading.Lock) -> None:
            try:
                with conn.makefile("rb") as requests:
                    conn.sendall(GREETING)
                    for line in requests:
                        if not line.endswith(b"\n"):
                            break  # Cut off. The client sends it again.
                        with busy:
                            if closed:
                                break  # The client is told below.
                            reply = answer(srv, line)
                            turn.acquire()  # Nobody else takes it before the store is `closed`.
                        try:
                            conn.sendall(reply + b"\n")
                        finally:
                            turn.release()
            except (OSError, Stopped):
                pass  # The client is gone, or is told below.
            finally:
                with busy:
                    if not closed:  # Else that is done below, once the client was told.
                        del clients[conn], replying[conn]
                        conn.close()

        with _socket_path(directory) as path:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)  # Left by a crash: we have the lock.
            mask = os.umask(0o177)  # The user's memories are nobody else's.
            try:
                listener.bind(path)
            finally:
                os.umask(mask)
            listener.listen(64)
            listener.settimeout(max(0.05, min(idle_secs / 4, 1.0)))
            try:
                idle_since = time.monotonic()
                while not stopping.is_set():
                    try:
                        conn, _ = listener.accept()
                    except TimeoutError:
                        with busy:
                            if clients:
                                idle_since = time.monotonic()
                        if time.monotonic() - idle_since >= idle_secs:
                            # Whoever connects from here on gets no greeting and tries again.
                            return 0
                        continue
                    conn.settimeout(None)
                    with busy:
                        turn = replying[conn] = threading.Lock()
                        clients[conn] = threading.Thread(
                            target=serve, args=(conn, turn), daemon=True
                        )
                        clients[conn].start()
                return 0
            finally:
                os.unlink(path)
                with busy:
                    closed = True
                # From here on no request is carried out, nor any that still waits for the model.
                # The clients have to be told: a request may have arrived that nobody read, and
                # macOS throws those away on a shutdown.
                give_up = time.monotonic() + 2.0  # On clients that do not read their replies.
                for conn in clients:
                    if replying[conn].acquire(timeout=max(0.0, give_up - time.monotonic())):
                        with contextlib.suppress(OSError):
                            conn.send(STOPPING, socket.MSG_DONTWAIT)
                        replying[conn].release()
                    with contextlib.suppress(OSError):
                        conn.shutdown(socket.SHUT_RDWR)
                # A thread that waits for the model is left behind. It does not touch the store.
                give_up = time.monotonic() + 0.2
                for conn, thread in clients.items():
                    thread.join(timeout=max(0.0, give_up - time.monotonic()))
                    conn.close()


# The clients


class HostError(Exception):
    pass


class Connection:
    __slots__ = ("sock", "replies")

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.replies: BinaryIO = sock.makefile("rb")

    @classmethod
    def open(cls, directory: str) -> Optional["Connection"]:
        sock = socket.socket(socket.AF_UNIX)
        try:
            with _socket_path(directory) as path:
                sock.connect(path)
            conn = cls(sock)
            if conn.replies.readline() == GREETING:
                return conn
        except OSError:
            pass
        sock.close()
        return None

    def close(self) -> None:
        self.replies.close()
        self.sock.close()


def connect(directory: str) -> Connection:
    """Connects to the host, starting one if there is none."""
    conn = Connection.open(directory)
    if conn is not None:
        return conn
    import subprocess

    deadline = time.monotonic() + START_TIMEOUT_SECS
    started: Optional[subprocess.Popen] = None
    delay = _POLL_MIN_SECS
    while True:
        status = started.poll() if started else IN_USE
        if status is not None and status > 0 and status != IN_USE:
            log = os.path.join(directory, LOG)
            raise HostError(f"could not open the store in {directory}, see {log}")
        if status is not None:
            # There is none, or it was killed. Or another is starting or closing: then this one
            # gives up at once.
            with open(os.path.join(directory, LOG), "ab") as log_file:
                started = subprocess.Popen(
                    [sys.executable, "-m", "kiban_omega_mcp", "--host", directory],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=log_file,
                    start_new_session=True,
                )
            delay = _POLL_MIN_SECS
        if time.monotonic() > deadline:
            raise HostError(f"{directory} is in use by a process that does not answer")
        time.sleep(delay)
        delay = min(delay * 2.0, _POLL_MAX_SECS)
        conn = Connection.open(directory)
        if conn is not None:
            return conn


def relay(directory: str, requests: BinaryIO, replies: BinaryIO) -> None:
    """Passes `requests` on to the host, and its answers back."""
    conn: Optional[Connection] = connect(directory)
    for line in requests:
        if not line.strip():
            continue
        line = line.rstrip(b"\r\n") + b"\n"
        reply = b""
        give_up = math.inf  # The model may take its time before a host stops.
        while time.monotonic() < give_up:
            try:
                conn = conn or connect(directory)
                conn.sock.sendall(line)
            except OSError:
                # The host was gone, and has not acted on this. Another one can.
                if conn:
                    conn.close()
                conn = None
                give_up = min(give_up, time.monotonic() + RETRY_SECS)
                continue
            except HostError as e:
                reply = _failure(line, str(e))
                break
            try:
                reply = conn.replies.readline()
            except OSError:
                reply = b""
            if reply == STOPPING:
                conn.close()
                conn = None
                give_up = min(give_up, time.monotonic() + RETRY_SECS)
                continue
            if not reply.endswith(b"\n"):
                conn.close()
                conn = None
                reply = _failure(line, "the memory process stopped; this may or may not be done")
            break
        else:
            reply = _failure(line, "the memory process keeps stopping")
        if reply.strip():
            replies.write(reply)
            replies.flush()
    if conn:
        conn.close()


def _failure(line: bytes, message: str) -> bytes:
    import json

    try:
        req: Any = json.loads(line)
    except ValueError:
        return b""
    if not isinstance(req, dict) or "id" not in req:
        return b""
    error = {"code": -32603, "message": message}
    return (
        json.dumps({"jsonrpc": "2.0", "id": req["id"], "error": error}, separators=(",", ":")).encode()
        + b"\n"
    )

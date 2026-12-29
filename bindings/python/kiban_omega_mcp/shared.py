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
import re
import socket
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO, Dict, Iterator, Mapping, Optional

from .sessions import CLIENT_NOTICE, MAX_LOOK, Roster

LOCK, SOCKET, LOG = "mcp.lock", "mcp.sock", "mcp.log"
GREETING = b"kiban-omega 1\n"
STOPPING = b"stopping\n"  # Instead of a reply: the request was not carried out.
IN_USE = 75  # Exit status of a host that found another one.
START_TIMEOUT_SECS = 60.0
RETRY_SECS = 15.0  # For a request that no host has carried out.
_POLL_MIN_SECS = 0.002
_POLL_MAX_SECS = 0.05

# The canonical resolver. One store, one path, shared by the MCP server and the CLI.
LEGACY_MCP_DEFAULT = ".kiban-memory"
LEGACY_CLI_DEFAULT = os.path.join(".local", "share", "kiban-omega")
CONFIG_STORE_PATH = os.path.join(".config", "kiban", "config.toml")
SECRET_GUARD_ENV = "KIBAN_OMEGA_SECRET_GUARD"
SECRET_GUARD_MODES = ("off", "redact", "reject")
_STORE_LANE = re.compile(r"wal_lane_\d{2}\.log")
_STORE_MARKERS = frozenset({"kiban_omega.meta", "kiban_omega.ckpt"})


class StoreError(Exception):
    """A store resolution or locking failure with its deterministic CLI exit code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class StoreLocked(StoreError):
    def __init__(self, directory: str, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        super().__init__(3, f"store {directory} is locked by another process{suffix}")


def has_store(directory: str) -> bool:
    """Whether `directory` already contains a Kiban store."""
    if not os.path.isdir(directory):
        return False
    try:
        names = os.listdir(directory)
    except OSError:
        return False
    return any(
        name in _STORE_MARKERS
        or _STORE_LANE.fullmatch(name)
        or name.startswith("kiban_omega.ckpt")
        for name in names
    )


def _expand_path(value: str, home_dir: Optional[str] = None) -> str:
    if home_dir is not None and (value == "~" or value.startswith("~/")):
        rest = value[2:] if value.startswith("~/") else ""
        return os.path.abspath(os.path.join(home_dir, rest))
    return os.path.abspath(os.path.expanduser(value))


def _read_config_store(path: str, home_dir: Optional[str] = None) -> Optional[str]:
    try:
        with open(path, "rb") as file:
            raw = file.read(1 << 20)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise StoreError(4, f"cannot read config {path}: {e}") from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise StoreError(4, f"config {path} is not UTF-8: {e}") from None
    try:
        import tomllib
    except ImportError:  # Python 3.10
        data: Any = _parse_simple_toml(text)
    else:
        try:
            data = tomllib.loads(text)
        except Exception as e:
            raise StoreError(4, f"invalid config {path}: {e}") from None
    if not isinstance(data, dict) or "store" not in data:
        return None
    value = data["store"]
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise StoreError(2, f"config {path}: store must be a non-empty path without NUL bytes")
    raw_store = value.strip()
    if raw_store == "~" or raw_store.startswith("~/"):
        store = _expand_path(raw_store, home_dir)
    elif os.path.isabs(os.path.expanduser(raw_store)):
        store = os.path.abspath(os.path.expanduser(raw_store))
    else:
        store = os.path.abspath(os.path.join(os.path.dirname(path), raw_store))
    return store


def _parse_simple_toml(text: str) -> Dict[str, Any]:
    """Fallback for Python 3.10 without tomllib: top-level string values only."""
    import ast

    data: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip().strip("\"'")
        raw_value = raw_value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise StoreError(4, "invalid config: unsupported TOML key")
        try:
            value = ast.literal_eval(raw_value)
        except (ValueError, SyntaxError):
            raise StoreError(4, "invalid config: unsupported TOML value") from None
        data[key] = value
    return data


def resolve_store(
    explicit: Optional[str] = None,
    *,
    create: bool = False,
    require_store: bool = True,
    environ: Optional[Mapping[str, str]] = None,
    home: Optional[str] = None,
) -> str:
    """The one store path resolver, used by both the MCP server and the CLI.

    Order: explicit `--dir`, `KIBAN_OMEGA_DIR`, `store` in
    `~/.config/kiban/config.toml`, an existing legacy default
    (`~/.kiban-memory` or `~/.local/share/kiban-omega`), then
    `~/.kiban-memory`. If both legacy defaults contain a store, resolution fails
    with code 78 rather than picking one. With `create=False`, the resolved
    directory must already exist (and, when `require_store=True`, hold a store).
    """
    env = os.environ if environ is None else environ
    if home is None:
        if environ is not None and env.get("HOME"):
            home_value = env["HOME"]
        else:
            from pathlib import Path

            home_value = str(Path.home())
        home_dir = os.path.abspath(os.path.expanduser(str(home_value)))
    else:
        home_dir = os.path.abspath(os.path.expanduser(str(home)))

    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip() or "\0" in explicit:
            raise StoreError(2, "--dir must be a non-empty path without NUL bytes")
        chosen = _expand_path(explicit, home_dir)
    else:
        env_dir = env.get("KIBAN_OMEGA_DIR")
        if env_dir:
            if "\0" in env_dir:
                raise StoreError(2, "KIBAN_OMEGA_DIR contains a NUL byte")
            chosen = _expand_path(env_dir, home_dir)
        else:
            config_path = os.path.join(home_dir, CONFIG_STORE_PATH)
            configured = _read_config_store(config_path, home_dir)
            if configured is not None:
                chosen = configured
            else:
                mcp_default = os.path.join(home_dir, LEGACY_MCP_DEFAULT)
                cli_default = os.path.join(home_dir, LEGACY_CLI_DEFAULT)
                mcp_has, cli_has = has_store(mcp_default), has_store(cli_default)
                if mcp_has and cli_has:
                    raise StoreError(
                        78,
                        "ambiguous legacy store configuration: both "
                        f"{mcp_default} and {cli_default} contain a store; "
                        "set KIBAN_OMEGA_DIR, --dir, or the store key in "
                        f"~/.config/kiban/config.toml to choose one",
                    )
                if mcp_has:
                    chosen = mcp_default
                elif cli_has:
                    chosen = cli_default
                else:
                    chosen = mcp_default

    if create:
        return chosen
    if require_store:
        if not has_store(chosen):
            if not os.path.isdir(chosen):
                raise StoreError(3, f"store directory does not exist: {chosen}")
            raise StoreError(3, f"no Kiban store found in {chosen}")
        return chosen
    if not os.path.isdir(chosen):
        raise StoreError(3, f"store directory does not exist: {chosen}")
    return chosen


def secret_guard_mode(environ: Optional[Mapping[str, str]] = None) -> str:
    """The secret-guard mode the store is opened with, and that the host reports."""
    env = os.environ if environ is None else environ
    raw = env.get(SECRET_GUARD_ENV)
    if raw is None or not raw.strip():
        return "redact"
    mode = raw.strip().lower()
    if mode not in SECRET_GUARD_MODES:
        raise StoreError(
            2, f"{SECRET_GUARD_ENV} must be one of {', '.join(SECRET_GUARD_MODES)}, got {raw!r}"
        )
    return mode


@contextlib.contextmanager
def exclusive_lock(directory: str) -> Iterator[None]:
    """Hold the store lock offline, without opening the database lock-free."""
    import fcntl

    path = os.path.join(directory, LOCK)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        pass
    lock = os.fdopen(fd, "r+", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.seek(0)
            holder = lock.read(32).strip()
            detail = f"pid {holder}" if holder else ""
            raise StoreLocked(directory, detail) from None
        lock.seek(0)
        lock.truncate()
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        yield
    finally:
        lock.close()


@contextlib.contextmanager
def socket_path(directory: str, name: str = SOCKET) -> Iterator[str]:
    """A name for a socket that fits the limit of about 100 bytes, however long the path is."""
    if not sys.platform.startswith("linux"):
        with tempfile.TemporaryDirectory(prefix="kiban-") as tmp:
            os.symlink(os.path.abspath(directory), os.path.join(tmp, "d"))
            yield os.path.join(tmp, "d", name)
        return
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{name}"
    finally:
        os.close(fd)


# The host


def host(directory: str) -> int:
    """Serves the store in `directory` until nobody needs it."""
    import fcntl
    import signal
    from kiban_omega import KibanOmega, KibanOmegaError
    from .activity import ActivityLog
    from .embed import Embedder
    from .inspection import InspectionServer, Inspector
    from .keys import signing_key_or_none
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

    guard = secret_guard_mode()
    key = signing_key_or_none(directory, create=True)
    with KibanOmega(directory, signing_key=key, secret_guard=guard) as db, socket.socket(socket.AF_UNIX) as listener:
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

        @contextlib.contextmanager
        def write_guard() -> Iterator[None]:
            """Serializes inspection writes with the agent sessions and the store close."""
            with busy:
                if closed:
                    raise KibanOmegaError("the store is closing")
                yield

        activity = ActivityLog(directory, host_session_id=os.urandom(8).hex())
        embedder = Embedder.from_env()
        srv = KibanOmegaMcpServer(db, embedder, aside, activity)
        roster = Roster()
        info = {
            "host_session_id": activity.host_session_id,
            "pid": os.getpid(),
            "started_at": time.time(),
            "secret_guard": guard,
            "signer_id": key[0] if key else None,
            "embedding_model": embedder.model if embedder else None,
        }
        inspector: Optional[InspectionServer] = None

        def serve(conn: socket.socket, turn: threading.Lock) -> None:
            session = roster.join()
            try:
                with conn.makefile("rb") as requests:
                    conn.sendall(GREETING)
                    for line in requests:
                        if not line.endswith(b"\n"):
                            break  # Cut off. The client sends it again.
                        with busy:
                            if closed:
                                break  # The client is told below.
                            reply = answer(srv, line, session)
                            turn.acquire()  # Nobody else takes it before the store is `closed`.
                        try:
                            conn.sendall(reply + b"\n")
                        finally:
                            turn.release()
            except (OSError, Stopped):
                pass  # The client is gone, or is told below.
            finally:
                roster.leave(session)
                with busy:
                    if not closed:  # Else that is done below, once the client was told.
                        del clients[conn], replying[conn]
                        conn.close()

        with socket_path(directory) as path:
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
                try:
                    inspector = InspectionServer(
                        Inspector(
                            db, srv.branches, roster, activity, info, write_guard=write_guard
                        ),
                        directory,
                        socket_path,
                    )
                except OSError as e:  # The agents can do without.
                    print(f"kiban-omega: no inspection socket: {e}", file=sys.stderr)
                idle_since = time.monotonic()
                while not stopping.is_set():
                    try:
                        conn, _ = listener.accept()
                    except TimeoutError:
                        with busy:
                            if clients or (inspector and inspector.connections):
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
                with contextlib.suppress(FileNotFoundError):  # Somebody deleted the directory.
                    os.unlink(path)
                with busy:
                    closed = True
                if inspector:
                    inspector.close()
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
                activity.close()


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
            with socket_path(directory) as path:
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
    notice = b""  # Tells a later host who the client is, as that does not say it again.

    def reconnect() -> Connection:
        new = connect(directory)
        if notice:
            try:
                new.sock.sendall(notice)
                if new.replies.readline() != b"\n":
                    raise ConnectionError("the host stops")
            except OSError:
                new.close()
                raise
        return new

    for line in requests:
        if not line.strip():
            continue
        line = line.rstrip(b"\r\n") + b"\n"
        if b'"initialize"' in line:
            notice = _client_notice(line) or notice
        tagged = _tag_client_cwd(line)
        reply = b""
        give_up = math.inf  # The model may take its time before a host stops.
        while time.monotonic() < give_up:
            try:
                conn = conn or reconnect()
                conn.sock.sendall(tagged)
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


def _safe_getcwd() -> Optional[str]:
    try:
        return os.getcwd()
    except OSError:
        return None


def _client_notice(line: bytes) -> bytes:
    """What to tell a new host about the client that sent this `initialize`. A host that is older
    than this ignores it, like any notification it does not know."""
    import json

    try:
        req: Any = json.loads(line)
        if req["method"] != "initialize":
            return b""
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        given = params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else {}
        info = {k: given[k][:MAX_LOOK] for k in ("name", "version") if isinstance(given.get(k), str)}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return b""
    notice = {
        "jsonrpc": "2.0",
        "method": CLIENT_NOTICE,
        "params": {"clientInfo": info, "kiban_cwd": _safe_getcwd()},
    }
    return json.dumps(notice, separators=(",", ":")).encode() + b"\n"


def _tag_client_cwd(line: bytes) -> bytes:
    """Attach the local client's working directory for the shared host, which may have been
    started from another directory. Requests from clients are otherwise unchanged."""
    import json

    try:
        req: Any = json.loads(line)
    except (ValueError, RecursionError):
        return line
    if not isinstance(req, dict):
        return line
    cwd = _safe_getcwd()
    if cwd is not None:
        req["_kiban_cwd"] = cwd
    return json.dumps(req, separators=(",", ":")).encode() + b"\n"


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

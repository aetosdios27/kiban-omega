"""The signing key of a store, for its `KPR1` provenance."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from typing import Optional, Tuple

SIGNING_KEY = "signing.key"


class BadKey(Exception):
    pass


def signing_key(directory: str, create: bool = False) -> Optional[Tuple[str, bytes]]:
    """The `(signer_id, key)` that the store in `directory` signs with, or `None` if it has none.

    The key is 32 random bytes in a file that only the user can read. With `create`, a store
    without one gets one, which is for whoever has the store's lock. A file that is something else
    is left alone: with another key, everything signed so far could not be checked any more.

    It proves that a memory went through a program that could read this file. It does not protect
    from other programs of the same user.
    """
    path = os.path.join(directory, SIGNING_KEY)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except FileNotFoundError:
        if not create:
            return None
        key = os.urandom(32)
        _write_new(path, key)
    except OSError as e:
        raise BadKey(f"cannot read {path}: {e}") from None
    else:
        with os.fdopen(fd, "rb") as file:
            key = file.read(33)
        if len(key) != 32:
            raise BadKey(f"{path} is not a key of 32 bytes")
    # Names the key without giving it away, so that another store's signature is recognized.
    name = hashlib.blake2b(key, digest_size=4, person=b"kiban-signer").hexdigest()
    return f"store-{name}", key


def signing_key_or_none(directory: str, create: bool = False) -> Optional[Tuple[str, bytes]]:
    """Without a usable key the store still works. It then signs nothing, and says so."""
    try:
        return signing_key(directory, create)
    except BadKey as e:
        print(f"kiban-omega: {e}, so nothing is signed or verified", file=sys.stderr)
        return None


def _write_new(path: str, key: bytes) -> None:
    new = path + ".new"
    try:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(new)  # Left by a crash.
        fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(key)
            file.flush()
            os.fsync(file.fileno())
        os.replace(new, path)
    except OSError as e:
        raise BadKey(f"cannot write {path}: {e}") from None

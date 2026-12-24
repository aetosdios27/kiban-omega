from __future__ import annotations

import os
import sys

from . import shared


def main() -> None:
    if sys.argv[1:2] == ["--host"]:
        sys.exit(shared.host(sys.argv[2]))
    db_dir = os.path.abspath(os.path.expanduser(os.environ.get("KIBAN_OMEGA_DIR") or "~/.kiban-memory"))
    os.makedirs(db_dir, mode=0o700, exist_ok=True)
    try:
        shared.relay(db_dir, sys.stdin.buffer, sys.stdout.buffer)
    except shared.HostError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

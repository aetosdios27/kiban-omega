from __future__ import annotations

import os
import sys

from . import shared


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--host"]:
        if len(args) != 2:
            print("error: --host needs a store directory", file=sys.stderr)
            sys.exit(2)
        try:
            sys.exit(shared.host(args[1]))
        except shared.StoreError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(e.code)
    if args:
        from .cli import run_cli

        sys.exit(run_cli(args))
    if sys.stdin is not None and sys.stdin.isatty():
        from .cli import print_help

        print_help()
        sys.exit(0)
    try:
        db_dir = shared.resolve_store(create=True)
    except shared.StoreError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(e.code)
    try:
        os.makedirs(db_dir, mode=0o700, exist_ok=True)
    except OSError as e:
        print(f"error: cannot create store directory {db_dir}: {e}", file=sys.stderr)
        sys.exit(4)
    try:
        shared.relay(db_dir, sys.stdin.buffer, sys.stdout.buffer)
    except shared.HostError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

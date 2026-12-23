"""Uses an installed kiban-omega wheel as an agent would: one session remembers, the next one finds."""

import json
import os
import subprocess
import sys
import tempfile


def session(directory, tool, **arguments):
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool, "arguments": arguments}},
    ]
    p = subprocess.run(
        [os.path.join(os.path.dirname(sys.executable), "kiban-omega")],
        input="".join(json.dumps(r) + "\n" for r in requests),
        env={**os.environ, "KIBAN_OMEGA_DIR": directory, "KIBAN_OMEGA_MCP_IDLE_SECS": "0.2"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    replies = p.stdout.splitlines()
    assert len(replies) == 2, (p.stdout, p.stderr)
    return replies[1]


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    session(d, "remember", content="Ana moved to Oslo in June", entities=["Ana", "Oslo"])
    found = session(d, "search", query="where does Ana live")
    assert "Ana moved to Oslo in June" in found, found
print("OK: remembered in one session, found in the next.")

"""MCP server for Kiban-Omega: JSON-RPC 2.0 over stdio, no dependencies.

No reply leaves before the writes behind it are on disk (`output_gate()`).
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional

from kiban_omega import CausalTokenVec, KibanOmega, KibanOmegaError, MemoryId

PROTOCOL_VERSIONS = ("2024-11-05", "2025-06-18")
MAX_RESULTS = 100

_AGENT = {
    "type": "integer",
    "default": 0,
    "minimum": 0,
    "maximum": 2**32 - 1,
    "description": "Whose memories. Agents never see each other's. Leave out if there is only one.",
}
_EMBEDDING = {
    "type": "array",
    "items": {"type": "number"},
    "description": "Optional embedding vector. Without one, matching goes by words and entities.",
}


def _count(default: int) -> Dict[str, Any]:
    return {"type": "integer", "default": default, "minimum": 1, "maximum": MAX_RESULTS}


def _tool(name: str, description: str, required: List[str], **properties: Any) -> Dict[str, Any]:
    schema = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "inputSchema": schema}


TOOLS = [
    _tool(
        "remember",
        "Store something worth remembering, so that `search` can find it later. It is on disk "
        "when this returns. Write it so it makes sense on its own, without this conversation.",
        ["content"],
        content={"type": "string"},
        agent_id=_AGENT,
        entities={
            "type": "array",
            "items": {"type": "string"},
            "description": "People, places, projects and things it is about. Memories that share "
            "one are connected, and search follows the connections.",
        },
        fact_key={
            "type": "string",
            "description": "For a fact that can change, a fixed name such as 'user:city'. A newer "
            "memory with the same name replaces the older one in search.",
        },
        importance={"type": "number", "default": 1.0, "description": "Relative to the others."},
        embedding=_EMBEDDING,
    ),
    _tool(
        "search",
        "Find memories by what they say. Returns their text, best match first. `superseded` "
        "means a newer version of that fact exists.",
        ["query"],
        query={"type": "string"},
        agent_id=_AGENT,
        k=_count(10),
        embedding=_EMBEDDING,
    ),
    _tool(
        "recent",
        "The memories stored last, newest first, with their text. At most 10.",
        [],
        agent_id=_AGENT,
        k=_count(10),
    ),
    _tool(
        "top_important",
        "The most important memories, with their text. Importance fades with age. At most 10.",
        [],
        agent_id=_AGENT,
        k=_count(10),
    ),
    _tool(
        "recall_by_id",
        "Read one memory by its id.",
        ["memory_id"],
        memory_id={"type": "string", "description": "32 hex digits, as returned by other tools."},
    ),
    _tool(
        "forget",
        "Delete memories for good, from search and from the disk. This cannot be undone. Pass "
        "several ids at once rather than calling it repeatedly.",
        ["memory_ids"],
        memory_ids={"type": "array", "items": {"type": "string"}, "minItems": 1},
        agent_id=_AGENT,
    ),
    _tool("sync", "Wait until everything written so far is on disk.", []),
    _tool("stats", "Storage statistics.", []),
]


class ToolError(Exception):
    """A mistake in a tool call, explained to the caller."""


def _agent_id(args: Dict[str, Any]) -> int:
    agent_id = int(args.get("agent_id", 0))
    # ctypes would silently wrap around, into another agent's memories.
    if not 0 <= agent_id < 2**32:
        raise ToolError(f"agent_id must be between 0 and {2**32 - 1}")
    return agent_id


def _k(args: Dict[str, Any]) -> int:
    return max(1, min(int(args.get("k", 10)), MAX_RESULTS))


def _memory_id(text: Any) -> MemoryId:
    try:
        return MemoryId.from_hex(str(text))
    except ValueError:
        raise ToolError(f"not a memory id (32 hex digits): {text!r}") from None


def _strings(args: Dict[str, Any], name: str) -> List[str]:
    value = args.get(name) or []
    if not isinstance(value, list):
        raise ToolError(f"{name} must be a list")
    return [str(v) for v in value]


class KibanOmegaMcpServer:
    """Answers MCP requests from one database."""

    def __init__(self, db: KibanOmega) -> None:
        self.db = db
        self.causal = CausalTokenVec()
        self.tools: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "remember": self._remember,
            "search": self._search,
            "recent": lambda args: self._listed(self.db.recent_for_agent, args),
            "top_important": lambda args: self._listed(self.db.top_important, args),
            "recall_by_id": self._recall,
            "forget": self._forget,
            "sync": self._sync,
            "stats": lambda args: self.db.stats(),
            # Earlier names.
            "remember_cognitive": self._remember,
            "search_cognitive": self._search,
            "recent_for_agent": lambda args: self._listed(self.db.recent_for_agent, args),
        }

    def handle_request(self, req: Any) -> Optional[Dict[str, Any]]:
        """The reply to `req`, or `None` if it does not get one."""
        if not isinstance(req, dict) or not isinstance(req.get("method"), str):
            return _error(None, -32600, "Invalid request")
        if "id" not in req:
            return None  # A notification.
        req_id, method = req["id"], req["method"]
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return _error(req_id, -32602, "params must be an object")

        if method == "initialize":
            wanted = params.get("protocolVersion")
            result: Dict[str, Any] = {
                "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "kiban-omega-mcp", "version": "0.1.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            if params.get("name") not in self.tools:
                return _error(req_id, -32602, f"Unknown tool: {params.get('name')}")
            result = self._call(self.tools[params["name"]], params.get("arguments") or {})
        else:
            return _error(req_id, -32601, f"Unknown method: {method}")
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _call(self, tool: Callable[..., Dict[str, Any]], args: Any) -> Dict[str, Any]:
        """Runs a tool. The model gets to see what went wrong, and can try again."""
        failed = True
        try:
            if not isinstance(args, dict):
                raise ToolError("arguments must be an object")
            text = json.dumps(tool(args), ensure_ascii=False)
            # Say nothing before the writes behind it are on disk.
            self.db.output_gate(self.causal)
            failed = False
        except ToolError as e:
            text = str(e)
        except KeyError as e:
            text = f"missing argument: {e.args[0]}"
        except (KibanOmegaError, TypeError, ValueError, OverflowError) as e:
            text = f"{type(e).__name__}: {e}"
        result: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
        if failed:
            result["isError"] = True
        return result

    def _text(self, mem_id: MemoryId) -> Optional[str]:
        val = self.db.get_id(mem_id)
        return None if val is None else val.decode("utf-8", errors="replace")

    def _remember(self, args: Dict[str, Any]) -> Dict[str, Any]:
        content = str(args["content"])
        if not content.strip():
            raise ToolError("content is empty")
        ts_secs, fact_key = args.get("ts_secs"), args.get("fact_key")
        mem_id, tok = self.db.put_memory_cognitive(
            _agent_id(args),
            content,
            embedding=[float(x) for x in args.get("embedding") or []],
            entities=_strings(args, "entities"),
            decay_lambda=float(args.get("lambda", 1e-5)),
            importance=float(args.get("importance", 1.0)),
            ts_secs=None if ts_secs is None else float(ts_secs),
            fact_key=None if fact_key is None else str(fact_key),
        )
        self.causal.record(tok)
        return {"memory_id": mem_id.to_hex()}

    def _search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        hits = self.db.search_cognitive(
            _agent_id(args),
            str(args.get("query", "")),
            query_embedding=[float(x) for x in args.get("embedding") or []],
            k=_k(args),
            abstention_threshold=float(args.get("abstention_threshold", 0.0)),
        )
        return {
            "hits": [
                {
                    "memory_id": h["memory_id"].to_hex(),
                    "content": self._text(h["memory_id"]),
                    "score": round(h["score"], 4),
                    "superseded": h["superseded"],
                }
                for h in hits
            ]
        }

    def _listed(self, read: Callable[..., list], args: Dict[str, Any]) -> Dict[str, Any]:
        ids = [self.db.memory_id_at(e.locator) for e in read(_agent_id(args), _k(args))]
        return {
            "entries": [
                {"memory_id": i.to_hex(), "content": self._text(i)} for i in ids if i is not None
            ]
        }

    def _recall(self, args: Dict[str, Any]) -> Dict[str, Any]:
        content = self._text(_memory_id(args["memory_id"]))
        return {"found": content is not None, "content": content}

    def _forget(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        # All ids are checked before any is deleted.
        ids = [_memory_id(i) for i in _strings(args, "memory_ids") or [args["memory_ids"]]]
        forgotten, not_found = [], []
        for mem_id in ids:
            tok = self.db.delete_memory(agent_id, mem_id)
            if tok is None:
                not_found.append(mem_id.to_hex())
            else:
                self.causal.record(tok)
                forgotten.append(mem_id.to_hex())
        # Also if all were gone already: an earlier call may have failed at this point.
        self.db.purge_deleted()
        return {"forgotten": forgotten, "not_found": not_found}

    def _sync(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self.db.sync_all()
        return {"synced": True}


def _error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def main() -> None:
    db_dir = os.environ.get("KIBAN_OMEGA_DIR", "./kiban_omega_mcp_data")
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(db_dir, exist_ok=True)
    # Two servers writing to one directory would destroy it.
    lock = open(os.path.join(db_dir, "mcp.lock"), "w", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"{db_dir} is in use by another server. Set KIBAN_OMEGA_DIR to use another one.")
    with lock, KibanOmega(db_dir) as db:
        srv = KibanOmegaMcpServer(db)
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                resp = srv.handle_request(json.loads(line))
            except ValueError as e:
                resp = _error(None, -32700, f"Parse error: {e}")
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()

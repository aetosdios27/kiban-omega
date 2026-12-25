"""MCP server for Kiban-Omega: JSON-RPC 2.0 over stdio, no dependencies.

No reply leaves before the writes behind it are on disk (`output_gate()`). Any number of servers
can use the same directory (see `shared`).
"""

from __future__ import annotations

import contextlib
import json
import time
import traceback
from typing import Any, Callable, ContextManager, Dict, List, Optional, Tuple

from kiban_omega import CausalTokenVec, KibanOmega, KibanOmegaError, MemoryId

from .embed import Embedder

PROTOCOL_VERSIONS = ("2024-11-05", "2025-06-18")
MAX_RESULTS = 100

# Clients show this to the model at the start of a session.
INSTRUCTIONS = (
    "Call `search` before you answer the first message of a session, and again when the topic "
    "changes. It holds what the user told you in earlier sessions: preferences, rules, things "
    "not to touch, decisions. They expect you to know these and will not mention them, and "
    "without looking you cannot tell that you are missing one. When they tell you something "
    "that will matter in later sessions, `remember` it. Memories can be out of date."
)

# Importance and age decide between memories that match equally well. With the default weight,
# a more important memory would come before several that match better.
WEIGHTS = {"temporal": 0.005}

# Which model the embeddings in the store are from.
MODEL_KEY = b"mcp:embedding_model"
CATCH_UP_BATCH = 32
CATCH_UP_SECS = 2.0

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
        "Look here before the first answer of a session. Finds what the user told you in earlier "
        "ones, by what it says. Best match first; the last ones may have little to do with the "
        "query. `superseded` means a newer version of that fact exists.",
        ["query"],
        query={"type": "string"},
        agent_id=_AGENT,
        k=_count(10),
        embedding=_EMBEDDING,
    ),
    _tool(
        "recent",
        "The memories stored last, newest first, with their text. At most 10. `superseded` means "
        "a newer version of that fact exists.",
        [],
        agent_id=_AGENT,
        k=_count(10),
    ),
    _tool(
        "top_important",
        "The most important memories, with their text. Importance fades with age. At most 10. "
        "`superseded` means a newer version of that fact exists.",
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
# Claude Code only shows the names of most tools until it looks them up. Not of this one.
next(t for t in TOOLS if t["name"] == "search")["_meta"] = {"anthropic/alwaysLoad": True}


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


class Stopped(Exception):
    """The store closed while a request waited for the model. The request was not carried out."""


class KibanOmegaMcpServer:
    """Answers MCP requests from one database. With an `embedder`, search also goes by meaning.

    One thread at a time, except that a request steps `aside` while it waits for the model. Others
    can then be carried out in full, so what it knew about the store may no longer hold after. If
    the store has closed, `aside` raises `Stopped` at its end.
    """

    def __init__(
        self,
        db: KibanOmega,
        embedder: Optional[Embedder] = None,
        aside: Callable[[], ContextManager[Any]] = contextlib.nullcontext,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.aside = aside
        # Memories (agent, id) that still need an embedding. `None` until somebody looked.
        self.to_embed: Optional[List[Tuple[int, MemoryId]]] = None
        self.embedding_now = 0  # How many of them a request is waiting for. They are not in there.
        self.causal = CausalTokenVec()
        self._causal_dirty = False
        if embedder is None:
            self._tools = TOOLS
        else:
            tools = json.loads(json.dumps(TOOLS))
            for tool in tools:
                tool["inputSchema"]["properties"].pop("embedding", None)
            self._tools = tools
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
                "instructions": INSTRUCTIONS,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self._tool_list()}
        elif method == "tools/call":
            if params.get("name") not in self.tools:
                return _error(req_id, -32602, f"Unknown tool: {params.get('name')}")
            result = self._call(self.tools[params["name"]], params.get("arguments") or {})
        else:
            return _error(req_id, -32601, f"Unknown method: {method}")
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _record_causal(self, tok: Any) -> None:
        self.causal.record(tok)
        self._causal_dirty = True

    def _call(self, tool: Callable[..., Dict[str, Any]], args: Any) -> Dict[str, Any]:
        """Runs a tool. The model gets to see what went wrong, and can try again."""
        failed = True
        try:
            if not isinstance(args, dict):
                raise ToolError("arguments must be an object")
            text = json.dumps(tool(args), ensure_ascii=False, separators=(",", ":"))
            # Say nothing before the writes behind it are on disk.
            if self._causal_dirty:
                self.db.output_gate(self.causal)
                self._causal_dirty = False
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

    def _tool_list(self) -> List[Dict[str, Any]]:
        return self._tools

    def _given_embedding(self, args: Dict[str, Any]) -> List[float]:
        given = [float(x) for x in args.get("embedding") or []]
        if given and self.embedder:
            raise ToolError(f"leave out embedding: this server makes them with {self.embedder.model}")
        return given

    def _use_model(self) -> None:
        """Call once the model has answered: makes sure that all embeddings are from it."""
        if self.to_embed is not None:
            return
        assert self.embedder is not None
        model = self.embedder.model.encode()
        known = self.db.embedding_dims()
        if self.db.get_key(MODEL_KEY) != model:
            by_agent: Dict[int, List[MemoryId]] = {}
            for agent_id, mem_id, dim in known:
                if dim:
                    by_agent.setdefault(agent_id, []).append(mem_id)
            for agent_id, ids in by_agent.items():
                self.db.set_embeddings(agent_id, ids, [[]] * len(ids))
            self._record_causal(self.db.put_key(MODEL_KEY, model))
            known = [(agent_id, mem_id, 0) for agent_id, mem_id, _ in known]
        self.to_embed = [(agent_id, mem_id) for agent_id, mem_id, dim in known if not dim]

    def _catch_up(self) -> None:
        """Embeds what was stored without the model, for a while. Unless another request is at it:
        the model works on one batch after the other, and the last one would time out."""
        assert self.embedder is not None and self.to_embed is not None
        if self.embedding_now:
            return
        end = time.monotonic() + CATCH_UP_SECS
        while self.to_embed and time.monotonic() < end:
            agent_id = self.to_embed[-1][0]
            ids: List[MemoryId] = []
            while self.to_embed and self.to_embed[-1][0] == agent_id and len(ids) < CATCH_UP_BATCH:
                ids.append(self.to_embed.pop()[1])
            texts = {i: t for i in ids if (t := self._text(i))}  # Or it was deleted since.
            if not texts:
                continue
            self.embedding_now = len(texts)
            try:
                with self.aside():
                    embeddings = self.embedder.texts(list(texts.values()))
            finally:
                self.embedding_now = 0
            if embeddings is None:
                self.to_embed += [(agent_id, i) for i in texts]
                return
            # Skips those that were deleted in the meantime.
            self.db.set_embeddings(agent_id, list(texts), embeddings)

    def _text(self, mem_id: MemoryId) -> Optional[str]:
        val = self.db.get_id(mem_id)
        return None if val is None else val.decode("utf-8", errors="replace")

    def _remember(self, args: Dict[str, Any]) -> Dict[str, Any]:
        content = str(args["content"])
        if not content.strip():
            raise ToolError("content is empty")
        ts_secs, fact_key = args.get("ts_secs"), args.get("fact_key")
        agent_id, embedding = _agent_id(args), self._given_embedding(args)
        if self.embedder:
            with self.aside():
                made = self.embedder.texts([content])
            if made:
                self._use_model()
                embedding = made[0]
        mem_id, tok = self.db.put_memory_cognitive(
            agent_id,
            content,
            embedding=embedding,
            entities=_strings(args, "entities"),
            decay_lambda=float(args.get("lambda", 1e-5)),
            importance=float(args.get("importance", 1.0)),
            ts_secs=None if ts_secs is None else float(ts_secs),
            fact_key=None if fact_key is None else str(fact_key),
        )
        self._record_causal(tok)
        if self.to_embed is not None and not embedding:
            self.to_embed.append((agent_id, mem_id))
        return {"memory_id": mem_id.to_hex()}

    def _search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id, embedding = _agent_id(args), self._given_embedding(args)
        query = str(args.get("query", ""))
        notes = {}
        if self.embedder and query.strip():
            with self.aside():
                made = self.embedder.query(query)
            if made:
                embedding = made
                self._use_model()
                self._catch_up()
                if left := len(self.to_embed or ()) + self.embedding_now:
                    notes["note"] = f"{left} older memories could only be matched by their words yet"
            else:
                notes["note"] = f"matched by words only, try other words too ({self.embedder.problem})"
        hits = self.db.search_cognitive(
            agent_id,
            query,
            query_embedding=embedding,
            k=_k(args),
            abstention_threshold=float(args.get("abstention_threshold", 0.0)),
            weights=WEIGHTS,
        )
        return {
            **notes,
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
        agent_id = _agent_id(args)
        ids = [self.db.memory_id_at(e.locator) for e in read(agent_id, _k(args))]
        return {
            "entries": [
                {
                    "memory_id": i.to_hex(),
                    "content": self._text(i),
                    "superseded": self.db.is_superseded(agent_id, i),
                }
                for i in ids
                if i is not None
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
                self._record_causal(tok)
                forgotten.append(mem_id.to_hex())
        # Also if all were gone already: an earlier call may have failed at this point.
        self.db.purge_deleted()
        return {"forgotten": forgotten, "not_found": not_found}

    def _sync(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self.db.sync_all()
        self._causal_dirty = False
        return {"synced": True}


def _error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def answer(srv: KibanOmegaMcpServer, line: bytes) -> bytes:
    """The reply to one line of input, empty if there is none."""
    try:
        resp = srv.handle_request(json.loads(line))
    except (ValueError, RecursionError) as e:
        resp = _error(None, -32700, f"Parse error: {e}")
    except Stopped:
        raise
    except Exception as e:  # A bug here must not take the other sessions down.
        traceback.print_exc()
        resp = _error(None, -32603, f"Internal error: {type(e).__name__}")
    return b"" if resp is None else json.dumps(resp, separators=(",", ":")).encode()


def main() -> None:
    from .__main__ import main as run
    run()


if __name__ == "__main__":
    main()

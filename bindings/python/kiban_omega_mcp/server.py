"""MCP server for Kiban-Omega: JSON-RPC 2.0 over stdio, no dependencies.

No reply leaves before the writes behind it are on disk (`output_gate()`). Any number of servers
can use the same directory (see `shared`).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, List, Optional, Tuple

from kiban_omega import CausalTokenVec, KibanOmega, KibanOmegaError, MemoryId

from . import repo_brain, staleness
from .activity import ActivityLog
from .embed import Embedder
from .sessions import CLIENT_NOTICE, CURRENT, UNKNOWN, Session

PROTOCOL_VERSIONS = ("2024-11-05", "2025-06-18")
MAX_RESULTS = 100
MAX_MEMORY_BYTES = 16384
DEFAULT_SEARCH_TOKENS = 2000
DEFAULT_BRIEF_TOKENS = 1200
MAX_CANDIDATES = 2000
UNTRUSTED_PREFIX = "[UNTRUSTED_EXTERNAL] "
UNTRUSTED_TRUSTS = ("untrusted_external", "tainted_session")
BRIEF_RECENT_K = 32

# Clients show this to the model at the start of a session.
INSTRUCTIONS = (
    "Call `brief` at the start of a session for a compact pack of repo invariants and recent "
    "memories, then `search` before answering the first message and whenever the topic changes. "
    "Search holds what the user told you in earlier sessions; without looking you cannot tell "
    "what you are missing. Use `remember` (with `scope` and `fact_key`) for durable facts. "
    "Search hides superseded and untrusted hits by default; inspect `brief` or `why` for trust. "
    "Use `as_of_valid`/`as_of_tx` for time travel, `changes` for history, and `why` for provenance."
)

# Importance and age decide between memories that match equally well. With the default weight,
# a more important memory would come before several that match better.
WEIGHTS = {"temporal": 0.005}

# Which model the embeddings in the store are from.
MODEL_KEY = b"mcp:embedding_model"

# The trust tiers that a tool call can give a memory. Not `human_signed`: a model calls the tools,
# also when it follows a text from somebody else, and there is no person here to ask.
TRUST_TIERS = ("untrusted_external", "tainted_session", "verified_agent")
CATCH_UP_BATCH = 32
CATCH_UP_SECS = 2.0

_AGENT = {
    "type": "integer",
    "default": 0,
    "minimum": 0,
    "maximum": 2**32 - 1,
    "description": "Agent id.",
}
_MEMORY_ID = {"type": "string", "description": "32-hex memory id."}


def _count(default: int) -> Dict[str, Any]:
    return {"type": "integer", "default": default, "minimum": 1, "maximum": MAX_RESULTS}


def _token_count(default: int) -> Dict[str, Any]:
    return {"type": "integer", "default": default, "minimum": 0, "maximum": 100000}


def _tool(name: str, description: str, required: List[str], /, **properties: Any) -> Dict[str, Any]:
    schema = {"type": "object", "properties": properties, "required": required}
    return {"name": name, "description": description, "inputSchema": schema}


TOOLS = [
    _tool(
        "remember",
        "Store a durable memory for `search` (max 16 KiB).",
        ["content"],
        content={"type": "string"},
        agent_id=_AGENT,
        entities={"type": "array", "items": {"type": "string"}, "description": "Linked entities."},
        fact_key={"type": "string", "description": "Mutable fact key; newer replaces older."},
        scope={"type": "string", "description": "Workspace scope."},
        valid_from={"type": "number", "description": "Unix time true from."},
        valid_to={"type": "number", "description": "Unix time it ends; search hides it then."},
        tx_time={"type": "number", "description": "Unix recorded time."},
        trust={
            "type": "string",
            "enum": list(TRUST_TIERS),
            "description": "Trust tier; untrusted_external for external text.",
        },
        source={"type": "string", "description": "Origin, e.g. user:cli."},
        importance={"type": "number", "default": 1.0},
    ),
    _tool(
        "brief",
        "Session-start pack: repo invariants, recent active memories, pending proposals.",
        [],
        workspace={"type": "string", "description": "Workspace scope."},
        repo={"type": "string", "description": "Repo path; default client cwd."},
        query={"type": "string", "description": "Optional focus query."},
        max_tokens=_token_count(DEFAULT_BRIEF_TOKENS),
        agent_id=_AGENT,
    ),
    _tool(
        "search",
        "Search long-term memory and trusted `.kiban/mem`; hides ended, superseded and "
        "untrusted hits by default. Check `signals`, `trusted`, `staleness`, `abstained`.",
        ["query"],
        query={"type": "string"},
        agent_id=_AGENT,
        k=_count(10),
        as_of_valid={"type": "number", "description": "What was true then."},
        as_of_tx={"type": "number", "description": "What was known then."},
        valid_between={
            "type": "array",
            "items": {"type": ["number", "null"]},
            "minItems": 2,
            "maxItems": 2,
            "description": "[start, end] window.",
        },
        scope={"type": "string", "description": "Scope filter."},
        include_global={"type": "boolean", "default": True, "description": "Include unscoped."},
        include_untrusted={"type": "boolean", "default": False, "description": "Include untrusted."},
        include_superseded={"type": "boolean", "default": False, "description": "Include old versions."},
        max_tokens=_token_count(DEFAULT_SEARCH_TOKENS),
        repo={"type": "string", "description": "Repo for overlay; default client cwd."},
    ),
    _tool(
        "changes",
        "Show how versioned facts (same `fact_key`) changed over time.",
        ["query"],
        query={"type": "string"},
        agent_id=_AGENT,
        k=_count(10),
        between={
            "type": "array",
            "items": {"type": ["number", "null"]},
            "minItems": 2,
            "maxItems": 2,
            "description": "[start, end] bounds.",
        },
    ),
    _tool(
        "why",
        "Inspect KPR1 provenance, trust, scope, times, and verification.",
        ["memory_id"],
        memory_id=_MEMORY_ID,
        agent_id=_AGENT,
    ),
    _tool(
        "fork",
        "Fork an isolated copy-on-write memory branch.",
        [],
        agent_id=_AGENT,
        name={"type": "string", "default": "fork"},
    ),
    _tool(
        "branch_remember",
        "Write a memory onto an isolated branch without touching main.",
        ["branch_id", "content"],
        branch_id={"type": "integer"},
        content={"type": "string"},
        scope={"type": "string"},
        fact_key={"type": "string"},
        entities={"type": "array", "items": {"type": "string"}},
        importance={"type": "number", "default": 1.0},
        trust={"type": "string", "enum": list(TRUST_TIERS)},
        source={"type": "string"},
    ),
    _tool(
        "branch_search",
        "Search main plus an unmerged branch overlay.",
        ["branch_id", "query"],
        branch_id={"type": "integer"},
        query={"type": "string"},
        k=_count(10),
    ),
    _tool("branch_diff", "Inspect a branch diff and digest.", ["branch_id"], branch_id={"type": "integer"}),
    _tool("branch_merge", "Merge a branch into main.", ["branch_id"], branch_id={"type": "integer"}),
    _tool("branch_discard", "Discard a branch.", ["branch_id"], branch_id={"type": "integer"}),
    _tool(
        "recent",
        "Latest memories, newest first.",
        [],
        agent_id=_AGENT,
        k=_count(10),
        max_tokens=_token_count(DEFAULT_SEARCH_TOKENS),
    ),
    _tool(
        "top_important",
        "Most important memories (importance fades with age).",
        [],
        agent_id=_AGENT,
        k=_count(10),
        max_tokens=_token_count(DEFAULT_SEARCH_TOKENS),
    ),
    _tool("recall_by_id", "Read one memory by id.", ["memory_id"], memory_id=_MEMORY_ID),
    _tool(
        "forget",
        "Delete memory ids; newest version of a fact_key reverts to previous. Use `forget_fact` "
        "to erase all versions.",
        ["memory_ids"],
        memory_ids={"type": "array", "items": {"type": "string"}, "minItems": 1},
        agent_id=_AGENT,
    ),
    _tool(
        "forget_fact",
        "Erase every version of a `fact_key` from disk.",
        ["fact_key"],
        fact_key={"type": "string"},
        agent_id=_AGENT,
    ),
    _tool(
        "fact_history",
        "Timeline of a `fact_key`, newest first.",
        ["fact_key"],
        fact_key={"type": "string"},
        agent_id=_AGENT,
    ),
    _tool(
        "propose",
        "Stage a shared repo fact for review via `kiban share`; never writes `.kiban/mem`.",
        ["content", "scope", "fact_key"],
        content={"type": "string"},
        scope={"type": "string", "description": "Scope directory."},
        fact_key={"type": "string", "description": "Stable fact key."},
        repo={"type": "string", "default": ".", "description": "Repo path; default client cwd."},
        entities={"type": "array", "items": {"type": "string"}},
        cites={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "symbol": {"type": "string"},
                    "digest": {"type": "string"},
                },
                "required": ["path", "symbol"],
            },
            "description": "Code citations.",
        },
        requires={
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "provider": {"type": "string"},
                    "credential": {"type": "string"},
                },
                "required": ["provider", "credential"],
            },
            "description": "Inert credential pointers.",
        },
        sup={"type": "array", "items": {"type": "string"}},
        reason={"type": "string", "default": ""},
    ),
    _tool("sync", "Wait until writes are durable on disk.", []),
    _tool("stats", "Storage statistics.", []),
]
# Claude Code only shows the names of most tools until it looks them up. Not these.
for _always_load in ("brief", "search"):
    next(t for t in TOOLS if t["name"] == _always_load)["_meta"] = {"anthropic/alwaysLoad": True}

# Accepted arguments include hidden legacy and compatibility names. None of these are advertised
# in `tools/list`, so models do not waste tokens on vectors or old names.
TOOL_ACCEPTED: Dict[str, set] = {
    "remember": {"content", "agent_id", "entities", "fact_key", "scope", "valid_from", "valid_to",
                 "tx_time", "trust", "source", "importance", "ts_secs", "lambda", "embedding"},
    "remember_cognitive": {"content", "agent_id", "entities", "fact_key", "scope", "valid_from",
                           "valid_to", "tx_time", "trust", "source", "importance", "ts_secs",
                           "lambda", "embedding"},
    "brief": {"workspace", "repo", "query", "max_tokens", "agent_id"},
    "search": {"query", "agent_id", "k", "as_of_valid", "as_of_tx", "valid_between", "embedding",
               "abstention_threshold", "scope", "include_global", "include_untrusted",
               "include_superseded", "max_tokens", "repo"},
    "search_cognitive": {"query", "agent_id", "k", "as_of_valid", "as_of_tx", "valid_between",
                         "embedding", "abstention_threshold", "scope", "include_global",
                         "include_untrusted", "include_superseded", "max_tokens", "repo"},
    "changes": {"query", "agent_id", "k", "between", "embedding"},
    "why": {"memory_id", "agent_id"},
    "blame": {"memory_id", "agent_id"},
    "fork": {"agent_id", "name"},
    "branch_remember": {"branch_id", "content", "scope", "fact_key", "entities", "importance",
                        "embedding", "trust", "source", "ts_secs"},
    "branch_search": {"branch_id", "query", "k", "embedding"},
    "branch_diff": {"branch_id"},
    "branch_merge": {"branch_id"},
    "branch_discard": {"branch_id"},
    "recent": {"agent_id", "k", "max_tokens"},
    "recent_for_agent": {"agent_id", "k", "max_tokens"},
    "top_important": {"agent_id", "k", "max_tokens"},
    "recall_by_id": {"memory_id"},
    "forget": {"memory_ids", "agent_id"},
    "forget_fact": {"fact_key", "agent_id"},
    "fact_history": {"fact_key", "agent_id"},
    "propose": {"content", "text", "scope", "fact_key", "key", "repo", "entities", "ents",
                "cites", "requires", "sup", "reason"},
    "sync": set(),
    "stats": set(),
}

# One of the keys in each tuple is required.
TOOL_REQUIRED: Dict[str, List[Tuple[str, ...]]] = {
    "remember": [("content",)],
    "remember_cognitive": [("content",)],
    "search": [("query",)],
    "search_cognitive": [("query",)],
    "changes": [("query",)],
    "why": [("memory_id",)],
    "blame": [("memory_id",)],
    "branch_remember": [("branch_id",), ("content",)],
    "branch_search": [("branch_id",), ("query",)],
    "branch_diff": [("branch_id",)],
    "branch_merge": [("branch_id",)],
    "branch_discard": [("branch_id",)],
    "recall_by_id": [("memory_id",)],
    "forget": [("memory_ids",)],
    "forget_fact": [("fact_key",)],
    "fact_history": [("fact_key",)],
    "propose": [("content", "text"), ("scope",), ("fact_key", "key")],
    "fork": [],
    "recent": [],
    "recent_for_agent": [],
    "top_important": [],
    "sync": [],
    "stats": [],
    "brief": [],
}

_CANONICAL_TOOL = {
    "remember_cognitive": "remember",
    "search_cognitive": "search",
    "blame": "why",
    "recent_for_agent": "recent",
}
_PUBLIC_ARGS: Dict[str, List[str]] = {
    t["name"]: list(t["inputSchema"]["properties"].keys()) for t in TOOLS
}
for _alias, _canon in _CANONICAL_TOOL.items():
    _PUBLIC_ARGS[_alias] = _PUBLIC_ARGS.get(_canon, [])


def _max_tokens(args: Dict[str, Any], default: int) -> int:
    raw = args.get("max_tokens", default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ToolError("max_tokens must be an integer") from None
    if value < 0:
        raise ToolError("max_tokens must be 0 or more")
    return value


def _estimate_tokens(items: List[Dict[str, Any]], key: str = "content") -> int:
    total = 0
    for item in items:
        value = item.get(key)
        if isinstance(value, str):
            total += len(value) // 4
    return total


def _date(at: float) -> Any:
    """`at` as a date a model can read, or the number itself if no calendar has it."""
    try:
        return datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    except (OverflowError, OSError, ValueError):
        return at


def _times(report: Optional[Dict[str, Any]], now: float) -> Dict[str, Any]:
    """Since when a memory is true, until when if it ends, and whether that is over or yet to come."""
    start, end = (report or {}).get("valid_from"), (report or {}).get("valid_to")
    out: Dict[str, Any] = {} if start is None else {"valid_from": _date(start)}
    if end is not None:
        out["valid_to"] = _date(end)
        if end <= now:
            out["ended"] = True
    if start is not None and start > now and "ended" not in out:
        out["not_yet"] = True
    return out


def _budget_items(
    items: List[Dict[str, Any]], max_tokens: int, key: str = "content"
) -> Tuple[List[Dict[str, Any]], bool]:
    """Keep items in order until the character budget is spent. Clips the last content."""
    budget_chars = max_tokens * 4
    used = 0
    out: List[Dict[str, Any]] = []
    truncated = False
    for item in items:
        value = item.get(key)
        text = value if isinstance(value, str) else ""
        remaining = budget_chars - used
        if remaining <= 0:
            truncated = True
            break
        if len(text) > remaining:
            clipped = dict(item)
            clipped[key] = text[:remaining]
            out.append(clipped)
            used += remaining
            truncated = True
            break
        out.append(item)
        used += len(text)
    return out, truncated


def _score_repo_fact(query: str, fact: Dict[str, Any]) -> float:
    q = query.strip().lower()
    if not q:
        return 0.5
    haystack = " ".join(
        [
            str(fact.get("text") or ""),
            str(fact.get("key") or ""),
            str(fact.get("scope") or ""),
            " ".join(str(e) for e in fact.get("ents") or []),
        ]
    ).lower()
    if q in haystack:
        return 1.0
    tokens = [tok for tok in re.findall(r"[a-z0-9_.:/-]+", q) if len(tok) >= 2]
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok in haystack)
    if hits == 0:
        return 0.0
    return round(0.85 * (hits / len(tokens)), 4)


def _fact_staleness(fact: Dict[str, Any], repo_root: Any) -> Tuple[str, List[Dict[str, Any]]]:
    cites = fact.get("cites") or []
    if not cites:
        return "none", []
    statuses: List[Dict[str, Any]] = []
    worst = "fresh"
    rank = {"fresh": 0, "cited_code_changed": 1, "symbol_missing": 2, "file_missing": 3}
    for cite in cites:
        res = staleness.check_citation(cite, repo_root)
        statuses.append(
            {
                "path": cite.get("path"),
                "symbol": cite.get("symbol"),
                "status": res["status"],
            }
        )
        if rank.get(res["status"], 1) > rank.get(worst, 0):
            worst = res["status"]
    return worst, statuses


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


def _trust(args: Dict[str, Any]) -> Optional[str]:
    trust = args.get("trust")
    if trust == "human_signed":
        raise ToolError(
            "human_signed is not for tool calls: only a person can sign. Leave out trust, or use "
            "verified_agent. Nothing was stored"
        )
    if trust is not None and trust not in TRUST_TIERS:
        raise ToolError(f"trust must be one of {', '.join(TRUST_TIERS)}")
    return trust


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
        activity: Optional[ActivityLog] = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.aside = aside
        self.activity = activity
        # Who forked each live branch, and when. Others may read it at any time.
        self.branches: Dict[int, Dict[str, Any]] = {}
        # Memories (agent, id) that still need an embedding. `None` until somebody looked.
        self.to_embed: Optional[List[Tuple[int, MemoryId]]] = None
        self.embedding_now = 0  # How many of them a request is waiting for. They are not in there.
        self.causal = CausalTokenVec()
        self._causal_dirty = False
        # Client working directories by Session identity, reported by the local relay.
        self._client_cwds: Dict[int, str] = {}
        # Never advertise hidden embedding vectors to models.
        self._tools = json.loads(json.dumps(TOOLS))
        for tool in self._tools:
            props = tool["inputSchema"]["properties"]
            for hidden in ("embedding",):
                props.pop(hidden, None)
        self.tools: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "remember": self._remember,
            "brief": self._brief,
            "search": self._search,
            "changes": self._changes,
            "why": self._why,
            "blame": self._why,
            "fork": self._fork,
            "branch_remember": self._branch_remember,
            "branch_search": self._branch_search,
            "branch_diff": lambda args: self.db.diff_memory_branch(int(args["branch_id"])),
            "branch_merge": self._branch_merge,
            "branch_discard": self._branch_discard,
            "recent": lambda args: self._listed(self.db.recent_for_agent, args),
            "top_important": lambda args: self._listed(self.db.top_important, args),
            "recall_by_id": self._recall,
            "forget": self._forget,
            "forget_fact": self._forget_fact,
            "fact_history": self._fact_history,
            "propose": self._propose,
            "sync": self._sync,
            "stats": lambda args: self.db.stats(),
            # Earlier names.
            "remember_cognitive": self._remember,
            "search_cognitive": self._search,
            "recent_for_agent": lambda args: self._listed(self.db.recent_for_agent, args),
        }

    def handle_request(
        self, req: Any, session: Optional[Session] = None
    ) -> Optional[Dict[str, Any]]:
        """The reply to `req`, or `None` if it does not get one. `session` is the connection that
        it came from."""
        token = CURRENT.set(session)
        try:
            return self._handle(req, session)
        finally:
            CURRENT.reset(token)

    def _handle(self, req: Any, session: Optional[Session]) -> Optional[Dict[str, Any]]:
        if not isinstance(req, dict) or not isinstance(req.get("method"), str):
            return _error(None, -32600, "Invalid request")
        if session:
            session.last_request_at = time.time()
            cwd = req.get("_kiban_cwd")
            if isinstance(cwd, str) and cwd and "\0" not in cwd:
                self._client_cwds[id(session)] = os.path.abspath(cwd)
            if req["method"] in ("initialize", CLIENT_NOTICE):
                given = req.get("params")
                info = given.get("clientInfo") if isinstance(given, dict) else None
                session.identify(info, lambda text: self.db.scrub_text(text)["action"] == "pass")
                if isinstance(given, dict):
                    cwd = given.get("kiban_cwd") or given.get("_kiban_cwd") or given.get("cwd")
                    if isinstance(cwd, str) and cwd and "\0" not in cwd:
                        self._client_cwds[id(session)] = os.path.abspath(cwd)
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
                "serverInfo": {"name": "kiban-omega-mcp", "version": "0.4.1"},
                "instructions": INSTRUCTIONS,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self._tool_list()}
        elif method == "tools/call":
            name = params.get("name")
            if name not in self.tools:
                return _error(req_id, -32602, f"Unknown tool: {name}")
            result = self._call(name, self.tools[name], params.get("arguments") or {})
        else:
            return _error(req_id, -32601, f"Unknown method: {method}")
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _record_causal(self, tok: Any) -> None:
        self.causal.record(tok)
        self._causal_dirty = True

    def _validate_args(self, name: str, args: Dict[str, Any]) -> None:
        accepted = TOOL_ACCEPTED.get(name, set())
        public = _PUBLIC_ARGS.get(name, [])
        for key in args:
            if key in accepted:
                continue
            if public:
                raise ToolError(
                    f"unknown argument {key!r} for {name}; expected one of: {', '.join(public)}"
                )
            raise ToolError(f"unknown argument {key!r} for {name}; it takes no arguments")
        for group in TOOL_REQUIRED.get(name, []):
            if not any(k in args and args[k] is not None for k in group):
                raise ToolError(f"missing argument: {group[0]}")

    def _call(
        self, name: str, tool: Callable[..., Dict[str, Any]], args: Any
    ) -> Dict[str, Any]:
        """Runs a tool. The model gets to see what went wrong, and can try again."""
        failed = True
        try:
            if not isinstance(args, dict):
                raise ToolError("arguments must be an object")
            self._validate_args(name, args)
            text = json.dumps(tool(args), ensure_ascii=False, separators=(",", ":"))
            # Say nothing before the writes behind it are on disk.
            if self._causal_dirty:
                self.db.output_gate(self.causal)
                self._causal_dirty = False
            failed = False
        except ToolError as e:
            text = str(e)
        except KeyError as e:
            # A KeyError from inside the store (such as an unknown branch) is not a missing arg.
            text = str(e.args[0]) if e.args else "not found"
        except (KibanOmegaError, PermissionError, TypeError, ValueError, OverflowError) as e:
            text = f"{type(e).__name__}: {e}"
        result: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
        if failed:
            result["isError"] = True
        return result

    def _tool_list(self) -> List[Dict[str, Any]]:
        return self._tools

    def _client_cwd(self, session: Optional[Session]) -> Optional[str]:
        if session is None:
            return os.getcwd()
        cwd = self._client_cwds.get(id(session))
        return cwd

    def _repo_path(
        self, args: Dict[str, Any], session: Optional[Session], *, overlay: bool
    ) -> Optional[str]:
        """Resolve a repo path against the client's cwd, never the shared host's cwd."""
        base = self._client_cwd(session)
        explicit = args.get("repo")
        if explicit is not None:
            raw = str(explicit)
            if "\0" in raw:
                raise ToolError("repo must not contain NUL bytes")
            if raw.startswith("~"):
                raw = os.path.expanduser(raw)
            if not raw.strip():
                raw = "."
        else:
            raw = "."
        if os.path.isabs(raw):
            target = raw
        else:
            if base is None:
                if overlay:
                    return None
                raise ToolError("cannot determine client working directory; pass an absolute repo")
            target = os.path.join(base, raw)
        target = os.path.abspath(target)
        try:
            proc = subprocess.run(
                ["git", "-C", target, "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            top = proc.stdout.strip()
            if top:
                return repo_brain.canonical_repo_path(top)
        except (subprocess.SubprocessError, OSError):
            pass
        if overlay:
            return None
        return repo_brain.canonical_repo_path(target)

    def _resolve_repo_facts(
        self, args: Dict[str, Any], session: Optional[Session], query: str
    ) -> List[Dict[str, Any]]:
        root = self._repo_path(args, session, overlay=True)
        if root is None:
            return []
        mem_dir = Path(root) / repo_brain.MEM_RELATIVE
        if not mem_dir.is_dir():
            return []
        try:
            brain = repo_brain.RepoBrain(root)
        except (OSError, ValueError, repo_brain.RepoBrainError):
            return []
        if not brain.trusted:
            return []
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for fact in brain.facts():
            score = _score_repo_fact(query, fact)
            if score <= 0.0:
                continue
            stale_status, cite_statuses = _fact_staleness(fact, root)
            row: Dict[str, Any] = {
                "memory_id": fact["id"],
                "content": fact.get("text", ""),
                "score": round(score, 4),
                "superseded": False,
                "scope": fact.get("scope"),
                "fact_key": fact.get("key"),
                "trust": "verified_agent",
                "verification": "repo",
                "trusted": True,
                "visibility": "repo",
                "signals": {
                    "lexical": round(score, 4),
                    "semantic": 0.0,
                    "graph": 0.0,
                    "temporal": 0.0,
                },
                "staleness": stale_status,
                "citations": cite_statuses,
                "disagreement": bool(fact.get("disagreement", False)),
            }
            if fact.get("competing_ids"):
                row["competing_ids"] = fact["competing_ids"]
            scored.append((score, row))
        scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("memory_id"))))
        return [row for _, row in scored]

    def _given_embedding(self, args: Dict[str, Any]) -> List[float]:
        given = [float(x) for x in args.get("embedding") or []]
        if given and self.embedder:
            raise ToolError(f"leave out embedding: this server makes them with {self.embedder.model}")
        return given

    def _screen(self, field: str, text: str, found: List[Tuple[str, str]]) -> str:
        """`text` as the store would keep it. Everything goes through here before it is sent to
        the embedding model, or anywhere else. The store checks again when it writes.

        Adds what the secret guard took out to `found`. If the store takes no text with a secret,
        this raises.
        """
        guarded = self.db.scrub_text(text)
        if guarded["action"] == "pass":
            return text
        if guarded["action"] == "reject":
            for rule in guarded["rules"]:
                if self.activity:
                    self.activity.guard(field, rule, "reject")
            raise ToolError(
                f"{field} looks like it has a credential in it ({', '.join(guarded['rules'])}). "
                "Nothing was stored. Try again without it"
            )
        found += [(field, rule) for rule in guarded["rules"]]
        return guarded["text"]

    def _screen_write(self, args: Dict[str, Any], *more: str) -> Tuple[str, List[Tuple[str, str]]]:
        """Checks all texts of a write. Returns the content to store, and what was taken out. The
        store does the same to the other fields when it writes them."""
        found: List[Tuple[str, str]] = []
        content = self._screen("content", str(args["content"]), found)
        for field in ("scope", "fact_key", *more):
            if args.get(field) is not None:
                self._screen(field, str(args[field]), found)
        for entity in ",".join(_strings(args, "entities")).split(","):  # As the store gets them.
            self._screen("entities", entity, found)
        return content, list(dict.fromkeys(found))

    def _log_write(
        self,
        mem_id: MemoryId,
        agent_id: int,
        found: List[Tuple[str, str]],
        trust: Optional[str],
        branch_id: Optional[int] = None,
    ) -> None:
        if self.activity:
            self.activity.write(mem_id.to_hex(), agent_id, branch_id, trust)
            for field, rule in found:
                self.activity.guard(field, rule, "redact", mem_id.to_hex())

    def _embed_query(self, query: str) -> Optional[List[float]]:
        """`None` if there is no embedding for it, for which `_no_embedding` has the reason."""
        assert self.embedder is not None
        guarded = self.db.scrub_text(query)
        if guarded["action"] == "reject":
            return None
        with self.aside():
            return self.embedder.query(guarded["text"])

    def _no_embedding(self, query: str) -> str:
        assert self.embedder is not None
        if self.db.scrub_text(query)["action"] == "reject":
            return "the query looks like it has a credential in it, so the model did not get it"
        return str(self.embedder.problem)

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
            texts = {}
            for i in ids:
                # What an earlier version stored may still have a secret in it. The model gets it
                # as it would be stored now, or not at all.
                if (text := self._text(i)) and (text := self.db.scrub_text(text)["text"]):
                    texts[i] = text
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
        try:
            val = self.db.get_id(mem_id)
        except KibanOmegaError:
            return None
        return None if val is None else val.decode("utf-8", errors="replace")

    def _check_size(self, content: Any) -> str:
        text = str(content)
        size = len(text.encode("utf-8"))
        if size > MAX_MEMORY_BYTES:
            raise ToolError(
                f"content is too large ({size} bytes); maximum is {MAX_MEMORY_BYTES} bytes (16 KiB)"
            )
        return text

    def _remember(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_content = self._check_size(args["content"])
        if not raw_content.strip():
            raise ToolError("content is empty")
        ts_secs, fact_key = args.get("ts_secs"), args.get("fact_key")
        scope = args.get("scope")
        valid_from = args.get("valid_from")
        valid_to = args.get("valid_to")
        tx_time = args.get("tx_time")
        trust = _trust(args)
        source = args.get("source")
        agent_id, embedding = _agent_id(args), self._given_embedding(args)
        content, found = self._screen_write(args, "source")
        if self.embedder:
            with self.aside():
                made = self.embedder.texts([content])
            if made:
                self._use_model()
                embedding = made[0]
        commitment: Optional[str] = None
        if trust is not None or source is not None:
            mem_id, tok, commitment = self.db.put_memory_with_provenance(
                agent_id,
                content,
                trust="verified_agent" if trust is None else trust,
                source="mcp" if source is None else str(source),
                scope=None if scope is None else str(scope),
                embedding=embedding,
                entities=_strings(args, "entities"),
                decay_lambda=float(args.get("lambda", 1e-5)),
                importance=float(args.get("importance", 1.0)),
                ts_secs=None if ts_secs is None else float(ts_secs),
                fact_key=None if fact_key is None else str(fact_key),
                valid_from=None if valid_from is None else float(valid_from),
                valid_to=None if valid_to is None else float(valid_to),
                tx_time=None if tx_time is None else float(tx_time),
            )
        else:
            mem_id, tok = self.db.put_memory_cognitive(
                agent_id,
                content,
                embedding=embedding,
                entities=_strings(args, "entities"),
                decay_lambda=float(args.get("lambda", 1e-5)),
                importance=float(args.get("importance", 1.0)),
                ts_secs=None if ts_secs is None else float(ts_secs),
                fact_key=None if fact_key is None else str(fact_key),
                valid_from=None if valid_from is None else float(valid_from),
                valid_to=None if valid_to is None else float(valid_to),
                tx_time=None if tx_time is None else float(tx_time),
                scope=None if scope is None else str(scope),
            )
        self._record_causal(tok)
        self._log_write(mem_id, agent_id, found, trust)
        if self.to_embed is not None and not embedding:
            self.to_embed.append((agent_id, mem_id))
        out: Dict[str, Any] = {
            "memory_id": mem_id.to_hex(),
            "status": "created",
            "redacted": list(dict.fromkeys(rule for _, rule in found)),
            "scope": None if scope is None else str(scope),
            "fact_key": None if fact_key is None else str(fact_key),
            "indexing": "semantic" if embedding else "lexical",
        }
        if commitment is not None:
            out["commitment"] = commitment
        return out

    def _blame(self, agent_id: int, mem_id: MemoryId) -> Optional[Dict[str, Any]]:
        try:
            return self.db.blame_memory(agent_id, mem_id)
        except KibanOmegaError:
            return None

    def _private_hit(self, agent_id: int, h: Dict[str, Any]) -> Dict[str, Any]:
        mem_id = h["memory_id"]
        content = self._text(mem_id)
        report = self._blame(agent_id, mem_id)
        prov = (report or {}).get("provenance") or {}
        trust = prov.get("trust") or "verified_agent"
        scope = (report or {}).get("scope") or None
        fact_key = (report or {}).get("fact_key") or None
        if trust == "untrusted_external" and content is not None:
            content = UNTRUSTED_PREFIX + content
        return {
            "memory_id": mem_id.to_hex(),
            "content": content,
            "score": round(h["score"], 4),
            "superseded": bool(h["superseded"]),
            **_times(report, time.time()),
            "scope": scope,
            "fact_key": fact_key,
            "trust": trust,
            "verification": (report or {}).get("verification") or "none",
            "trusted": trust not in UNTRUSTED_TRUSTS,
            "visibility": "private",
            "signals": {
                "lexical": round(float(h.get("lexical_score", 0.0)), 4),
                "semantic": round(float(h.get("semantic_score", 0.0)), 4),
                "graph": round(float(h.get("graph_score", 0.0)), 4),
                "temporal": round(float(h.get("temporal_score", 0.0)), 4),
            },
        }

    @staticmethod
    def _scope_matches(hit: Dict[str, Any], scope: Optional[str], include_global: bool) -> bool:
        if scope is None:
            return True
        hit_scope = hit.get("scope")
        if hit_scope == scope:
            return True
        return include_global and hit_scope in (None, "")

    def _search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id, embedding = _agent_id(args), self._given_embedding(args)
        query = str(args.get("query", ""))
        notes: Dict[str, Any] = {}
        if self.embedder and query.strip():
            made = self._embed_query(query)
            if made:
                embedding = made
                self._use_model()
                self._catch_up()
                if left := len(self.to_embed or ()) + self.embedding_now:
                    notes["note"] = f"{left} older memories could only be matched by their words yet"
            else:
                notes["note"] = f"matched by words only, try other words too ({self._no_embedding(query)})"
        as_of_valid = args.get("as_of_valid")
        as_of_tx = args.get("as_of_tx")
        vb_raw = args.get("valid_between")
        valid_between: Optional[Tuple[Optional[float], Optional[float]]] = None
        if vb_raw is not None:
            if not isinstance(vb_raw, list) or len(vb_raw) != 2:
                raise ToolError("valid_between must be a [start, end] pair")
            valid_between = (
                None if vb_raw[0] is None else float(vb_raw[0]),
                None if vb_raw[1] is None else float(vb_raw[1]),
            )
        k = _k(args)
        max_tokens = _max_tokens(args, DEFAULT_SEARCH_TOKENS)
        include_untrusted = bool(args.get("include_untrusted", False))
        include_superseded = bool(args.get("include_superseded", False))
        include_global = bool(args.get("include_global", True))
        scope_arg = args.get("scope")
        scope = None if scope_arg is None else str(scope_arg)
        filters_active = (
            not include_superseded or not include_untrusted or scope is not None
        )
        cand_k = max(k, min(64, MAX_CANDIDATES)) if filters_active else k

        def passes(hit: Dict[str, Any]) -> bool:
            if not include_superseded and hit["superseded"]:
                return False
            if not include_untrusted and hit["trust"] in ("untrusted_external", "tainted_session"):
                return False
            return self._scope_matches(hit, scope, include_global)

        while True:
            raw = self.db.search_cognitive(
                agent_id,
                query,
                query_embedding=embedding,
                k=cand_k,
                abstention_threshold=float(args.get("abstention_threshold", 0.0)),
                as_of_valid=None if as_of_valid is None else float(as_of_valid),
                as_of_tx=None if as_of_tx is None else float(as_of_tx),
                valid_between=valid_between,
                weights=WEIGHTS,
            )
            built = [self._private_hit(agent_id, h) for h in raw]
            filtered = [h for h in built if passes(h)]
            if (
                not filters_active
                or len(filtered) >= k
                or len(raw) < cand_k
                or cand_k >= MAX_CANDIDATES
            ):
                break
            cand_k = min(MAX_CANDIDATES, cand_k * 2)

        is_historical = as_of_valid is not None or as_of_tx is not None or valid_between is not None
        repo_hits = (
            []
            if is_historical
            else [
                h
                for h in self._resolve_repo_facts(args, CURRENT.get(), query)
                if self._scope_matches(h, scope, include_global)
            ]
        )
        merged = sorted(
            filtered + repo_hits,
            key=lambda hit: (-float(hit.get("score") or 0.0), str(hit.get("memory_id"))),
        )
        selected = merged[:k]
        hits, budget_truncated = _budget_items(selected, max_tokens)
        return {
            **notes,
            "now": _date(time.time()),
            "hits": hits,
            "estimated_tokens": _estimate_tokens(hits),
            "truncated": bool(budget_truncated or len(selected) < len(merged)),
            "remaining_matches": max(0, len(merged) - len(hits)),
            "abstained": len(merged) == 0,
            "retrieval": {
                "lexical": True,
                "semantic": bool(embedding),
                "graph": True,
            },
        }

    def _changes(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id, embedding = _agent_id(args), self._given_embedding(args)
        query = str(args.get("query", ""))
        if self.embedder and query.strip():
            made = self._embed_query(query)
            if made:
                embedding = made
                self._use_model()
                self._catch_up()
        bw_raw = args.get("between")
        between: Optional[Tuple[Optional[float], Optional[float]]] = None
        if bw_raw is not None:
            if not isinstance(bw_raw, list) or len(bw_raw) != 2:
                raise ToolError("between must be a [start, end] pair")
            between = (
                None if bw_raw[0] is None else float(bw_raw[0]),
                None if bw_raw[1] is None else float(bw_raw[1]),
            )
        rows = self.db.search_cognitive_changes(
            agent_id,
            query,
            query_embedding=embedding,
            k=_k(args),
            between=between,
        )
        return {
            "changes": [
                {
                    "before": c["before"].to_hex(),
                    "before_content": self._text(c["before"]),
                    "after": c["after"].to_hex(),
                    "after_content": self._text(c["after"]),
                    "changed_at": c["changed_at"],
                    "drift": None if c["drift"] is None else round(c["drift"], 4),
                    "score": round(c["score"], 4),
                }
                for c in rows
            ]
        }

    def _why(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        mem_id = _memory_id(args["memory_id"])
        report = self.db.blame_memory(agent_id, mem_id)
        if report is None:
            return {
                "found": False,
                "memory_id": mem_id.to_hex(),
                "signature_valid": False,
                "trusted": False,
            }
        trust = (report.get("provenance") or {}).get("trust") or "verified_agent"
        return {
            "found": True,
            **report,
            "signature_valid": bool(report.get("verified")),
            "trusted": trust not in UNTRUSTED_TRUSTS,
        }

    def _fork(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        found: List[Tuple[str, str]] = []
        name = self._screen("name", str(args.get("name") or "fork"), found)
        branch_id = self.db.fork_memory_branch(agent_id, name)
        session = CURRENT.get()
        self.branches[branch_id] = {
            "agent_id": agent_id,
            "client": session.name if session else UNKNOWN,
            "forked_at": time.time(),
        }
        if self.activity:
            self.activity.fork(branch_id, agent_id, None if found else name)
            for field, rule in dict.fromkeys(found):
                self.activity.guard(field, rule, "redact")
        return {"branch_id": branch_id}

    def _branch_remember(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_content = self._check_size(args["content"])
        if not raw_content.strip():
            raise ToolError("content is empty")
        branch_id, trust = int(args["branch_id"]), _trust(args) or "verified_agent"
        embedding = self._given_embedding(args)
        content, found = self._screen_write(args, "source")
        if self.embedder:
            with self.aside():
                made = self.embedder.texts([content])
            if made:
                embedding = made[0]
        ts_secs = args.get("ts_secs")
        source = "branch" if args.get("source") is None else str(args["source"])
        mem_id, commitment = self.db.put_memory_on_branch(
            branch_id,
            content,
            trust=trust,
            source=source,
            scope=None if args.get("scope") is None else str(args["scope"]),
            fact_key=None if args.get("fact_key") is None else str(args["fact_key"]),
            entities=_strings(args, "entities"),
            importance=float(args.get("importance", 1.0)),
            embedding=embedding,
            ts_secs=None if ts_secs is None else float(ts_secs),
        )
        agent_id = branch_id >> 32  # That is how the store makes branch IDs.
        self._log_write(mem_id, agent_id, found, trust, branch_id)
        return {
            "memory_id": mem_id.to_hex(),
            "status": "created",
            "redacted": list(dict.fromkeys(rule for _, rule in found)),
            "scope": None if args.get("scope") is None else str(args["scope"]),
            "fact_key": None if args.get("fact_key") is None else str(args["fact_key"]),
            "indexing": "semantic" if embedding else "lexical",
            "commitment": commitment,
        }

    def _branch_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", ""))
        branch_id = int(args["branch_id"])
        embedding = self._given_embedding(args)
        if self.embedder and query.strip():
            embedding = self._embed_query(query) or embedding
        hits = self.db.search_memory_branch(
            branch_id, query, query_embedding=embedding, k=_k(args)
        )
        entries: Dict[str, Dict[str, Any]] = {}
        try:
            diff = self.db.diff_memory_branch_detailed(branch_id)
            for entry in diff.get("entries", []):
                if isinstance(entry, dict) and entry.get("memory_id"):
                    entries[str(entry["memory_id"])] = entry
        except (KibanOmegaError, KeyError):
            pass
        branch_agent = branch_id >> 32
        rows: List[Dict[str, Any]] = []
        for h in hits:
            mem_id = h["memory_id"]
            mid_hex = mem_id.to_hex()
            entry = entries.get(mid_hex) or {}
            after = entry.get("after") or {}
            before = entry.get("before") or {}
            side = after if after else before
            content = self._text(mem_id)
            if content is None:
                content = side.get("text_preview")
                if content is None:
                    content = entry.get("text_preview")
            scope = side.get("scope") if side.get("scope") is not None else None
            fact_key = entry.get("fact_key")
            trust = entry.get("trust") or side.get("trust")
            times = side
            if content is None or scope is None or fact_key is None or trust is None:
                try:
                    report = self.db.blame_memory(branch_agent, mem_id)
                except KibanOmegaError:
                    report = None
                times = side or report
                prov = (report or {}).get("provenance") or {}
                if content is None:
                    content = (report or {}).get("safe_text")
                if scope is None:
                    scope = (report or {}).get("scope") or None
                if fact_key is None:
                    fact_key = (report or {}).get("fact_key")
                if trust is None:
                    trust = prov.get("trust")
            rows.append(
                {
                    "memory_id": mid_hex,
                    "content": content,
                    "score": round(h["score"], 4),
                    "superseded": h["superseded"],
                    **_times(times, time.time()),
                    "scope": scope,
                    "fact_key": fact_key,
                    "trust": trust or "verified_agent",
                }
            )
        return {"hits": rows}

    def _branch_merge(self, args: Dict[str, Any]) -> Dict[str, Any]:
        branch_id = int(args["branch_id"])
        outcome = self.db.merge_memory_branch(branch_id)
        self.branches.pop(branch_id, None)
        if self.activity:
            self.activity.merge(branch_id, outcome)
        return outcome

    def _branch_discard(self, args: Dict[str, Any]) -> Dict[str, Any]:
        branch_id = int(args["branch_id"])
        self.db.discard_memory_branch(branch_id)
        self.branches.pop(branch_id, None)
        if self.activity:
            self.activity.discard(branch_id)
        return {"discarded": True}

    def _listed(self, read: Callable[..., list], args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        max_tokens = _max_tokens(args, DEFAULT_SEARCH_TOKENS)
        ids = [self.db.memory_id_at(e.locator) for e in read(agent_id, _k(args))]
        now = time.time()
        entries = [
            {
                "memory_id": i.to_hex(),
                "content": self._text(i),
                "superseded": self.db.is_superseded(agent_id, i),
                **_times(self._blame(agent_id, i), now),
            }
            for i in ids
            if i is not None
        ]
        out, budget_truncated = _budget_items(entries, max_tokens)
        return {
            "entries": out,
            "estimated_tokens": _estimate_tokens(out),
            "truncated": bool(budget_truncated or len(out) < len(entries)),
            "remaining_matches": max(0, len(entries) - len(out)),
            "abstained": len(entries) == 0,
            "retrieval": {
                "lexical": False,
                "semantic": bool(self.embedder),
                "graph": False,
            },
        }

    def _recall(self, args: Dict[str, Any]) -> Dict[str, Any]:
        content = self._text(_memory_id(args["memory_id"]))
        return {"found": content is not None, "content": content}

    def _brief(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        max_tokens = _max_tokens(args, DEFAULT_BRIEF_TOKENS)
        workspace_arg = args.get("workspace")
        workspace = None if workspace_arg is None else str(workspace_arg)
        query = str(args.get("query") or "")
        session = CURRENT.get()
        try:
            repo_root = self._repo_path(args, session, overlay=False)
        except ToolError:
            repo_root = None

        repo_invariants: List[Dict[str, Any]] = []
        if repo_root is not None and (Path(repo_root) / repo_brain.MEM_RELATIVE).is_dir():
            try:
                brain = repo_brain.RepoBrain(repo_root)
            except (OSError, ValueError, repo_brain.RepoBrainError):
                brain = None
            if brain is not None and brain.trusted:
                for fact in brain.facts():
                    stale_status, cite_statuses = _fact_staleness(fact, repo_root)
                    row: Dict[str, Any] = {
                        "memory_id": fact["id"],
                        "content": fact.get("text", ""),
                        "scope": fact.get("scope"),
                        "fact_key": fact.get("key"),
                        "visibility": "repo",
                        "trust": "verified_agent",
                        "verification": "repo",
                        "trusted": True,
                        "staleness": stale_status,
                        "citations": cite_statuses,
                        "disagreement": bool(fact.get("disagreement", False)),
                    }
                    if fact.get("competing_ids"):
                        row["competing_ids"] = fact["competing_ids"]
                    repo_invariants.append(row)

        recent_rows: List[Dict[str, Any]] = []
        seen: set = set()
        if query:
            search_args: Dict[str, Any] = {
                "agent_id": agent_id,
                "query": query,
                "k": 10,
                "max_tokens": max(max_tokens, 200),
            }
            if workspace is not None:
                search_args["scope"] = workspace
                search_args["include_global"] = True
            if args.get("repo") is not None:
                search_args["repo"] = args["repo"]
            try:
                search_result = self._search(search_args)
            except ToolError:
                search_result = {"hits": []}
            for hit in search_result.get("hits", []):
                if hit.get("visibility") != "private" or not hit.get("trusted", True):
                    continue
                mid_hex = str(hit.get("memory_id"))
                if workspace is not None and not self._scope_matches(hit, workspace, True):
                    continue
                recent_rows.append(
                    {
                        "memory_id": mid_hex,
                        "content": hit.get("content"),
                        **{name: hit[name] for name in ("valid_from", "valid_to", "not_yet") if name in hit},
                        "scope": hit.get("scope"),
                        "fact_key": hit.get("fact_key"),
                        "trust": hit.get("trust"),
                        "verification": hit.get("verification"),
                    }
                )
                seen.add(mid_hex)
        now = time.time()
        for entry in self.db.recent_for_agent(agent_id, BRIEF_RECENT_K):
            mid = self.db.memory_id_at(entry.locator)
            if mid is None:
                continue
            mid_hex = mid.to_hex()
            if mid_hex in seen:
                continue
            content = self._text(mid)
            if content is None:
                continue
            report = self._blame(agent_id, mid)
            times = _times(report, now)
            if report is None or report.get("superseded") or "ended" in times:
                continue
            prov = report.get("provenance") or {}
            trust = prov.get("trust") or "verified_agent"
            if trust in UNTRUSTED_TRUSTS:
                continue
            scope = report.get("scope") or None
            if workspace is not None and not (scope == workspace or scope in (None, "")):
                continue
            recent_rows.append(
                {
                    "memory_id": mid_hex,
                    "content": content,
                    **times,
                    "scope": scope,
                    "fact_key": report.get("fact_key") or None,
                    "trust": trust,
                    "verification": report.get("verification") or "none",
                }
            )
            seen.add(mid_hex)

        pending = 0
        if repo_root is not None:
            try:
                pending = len(repo_brain.list_proposals(repo_root, status="pending"))
            except repo_brain.RepoBrainError:
                pending = 0

        inv_out, inv_truncated = _budget_items(repo_invariants, max_tokens)
        used_chars = sum(
            len(row["content"]) for row in inv_out if isinstance(row.get("content"), str)
        )
        remaining_tokens = max(0, max_tokens - used_chars // 4)
        recent_out, recent_truncated = _budget_items(recent_rows, remaining_tokens)
        total_tokens = _estimate_tokens(inv_out) + _estimate_tokens(recent_out)
        truncated = bool(
            inv_truncated
            or recent_truncated
            or len(inv_out) < len(repo_invariants)
            or len(recent_out) < len(recent_rows)
        )
        return {
            "now": _date(now),
            "repo_invariants": inv_out,
            "recent_memories": recent_out,
            "pending_proposals": pending,
            "retrieval": {
                "lexical": True,
                "semantic": bool(self.embedder),
                "graph": True,
            },
            "estimated_tokens": total_tokens,
            "truncated": truncated,
        }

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

    def _forget_fact(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        fact_key = str(args["fact_key"]).strip()
        if not fact_key:
            raise ToolError("fact_key is empty")
        deleted = self.db.forget_fact(agent_id, fact_key)
        return {"fact_key": fact_key, "deleted": [m.to_hex() for m in deleted]}

    def _fact_history(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id = _agent_id(args)
        fact_key = str(args["fact_key"]).strip()
        if not fact_key:
            raise ToolError("fact_key is empty")
        return {"fact_key": fact_key, "versions": self.db.fact_history(agent_id, fact_key)}

    def _propose(self, args: Dict[str, Any]) -> Dict[str, Any]:
        session = CURRENT.get()
        repo = self._repo_path(args, session, overlay=False)
        content = args.get("content") if args.get("content") is not None else args.get("text")
        fact_key = args.get("fact_key") if args.get("fact_key") is not None else args.get("key")
        if content is None:
            raise ToolError("missing argument: content")
        if fact_key is None:
            raise ToolError("missing argument: fact_key")
        raw_ents = args.get("entities") if args.get("entities") is not None else args.get("ents")
        if raw_ents is None:
            ents: List[str] = []
        elif not isinstance(raw_ents, list):
            raise ToolError("entities must be a list")
        else:
            ents = [str(v) for v in raw_ents]
        sup = _strings(args, "sup") or None
        try:
            prop = repo_brain.propose_share(
                repo=repo,
                text=str(content),
                scope=str(args["scope"]),
                key=str(fact_key),
                ents=ents,
                cites=args.get("cites"),
                requires=args.get("requires"),
                sup=sup,
                reason=str(args.get("reason") or ""),
                secret_scanner=self.db.scrub_text,
            )
        except repo_brain.RepoBrainError as e:
            raise ToolError(str(e)) from None
        return {
            "proposal_id": prop["id"],
            "status": prop["status"],
            "repo": prop["repo"],
            "scope": prop["scope"],
            "key": prop["key"],
            "fact_key": prop["key"],
            "next_step": f"Run 'kiban share {prop['id']}' to review and write to .kiban/mem/.",
        }

    def _sync(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self.db.sync_all()
        self._causal_dirty = False
        return {"synced": True}


def _error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def answer(srv: KibanOmegaMcpServer, line: bytes, session: Optional[Session] = None) -> bytes:
    """The reply to one line of input, empty if there is none."""
    req_id: Any = None
    try:
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            req_id = parsed.get("id")
        resp = srv.handle_request(parsed, session)
    except (ValueError, RecursionError) as e:
        resp = _error(None, -32700, f"Parse error: {e}")
    except Stopped:
        raise
    except Exception as e:  # A bug here must not take the other sessions down.
        traceback.print_exc()
        resp = _error(req_id, -32603, f"Internal error: {type(e).__name__}")
    return b"" if resp is None else json.dumps(resp, separators=(",", ":")).encode()


def main() -> None:
    from .__main__ import main as run
    run()


if __name__ == "__main__":
    main()

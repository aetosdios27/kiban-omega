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

from . import repo_brain
from .activity import ActivityLog
from .embed import Embedder
from .sessions import CLIENT_NOTICE, CURRENT, UNKNOWN, Session

PROTOCOL_VERSIONS = ("2024-11-05", "2025-06-18")
MAX_RESULTS = 100

# Clients show this to the model at the start of a session.
INSTRUCTIONS = (
    "Call `search` before you answer the first message of a session, and again when the topic "
    "changes. It holds what the user told you in earlier sessions: preferences, rules, things "
    "not to touch, decisions. They expect you to know these and will not mention them, and "
    "without looking you cannot tell that you are missing one. When they tell you something "
    "that will matter in later sessions, `remember` it (with `scope` for project memories and "
    "`fact_key` for mutable facts). Use `as_of_valid`/`as_of_tx` on `search` for time travel, "
    "`changes` for what changed over time, and `why` to inspect cryptographic provenance."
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
    "description": "Whose memories. Agents never see each other's. Leave out if there is only one.",
}
_EMBEDDING = {
    "type": "array",
    "items": {"type": "number"},
    "description": "Optional embedding vector. Without one, matching goes by words and entities.",
}


def _count(default: int) -> Dict[str, Any]:
    return {"type": "integer", "default": default, "minimum": 1, "maximum": MAX_RESULTS}


def _tool(name: str, description: str, required: List[str], /, **properties: Any) -> Dict[str, Any]:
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
        scope={
            "type": "string",
            "description": "Optional project/workspace scope name (e.g. 'kiban').",
        },
        valid_from={
            "type": "number",
            "description": "Optional Unix timestamp when this fact started being true.",
        },
        valid_to={
            "type": "number",
            "description": "Optional Unix timestamp when this fact stopped being true.",
        },
        tx_time={
            "type": "number",
            "description": "Optional Unix timestamp when this fact was recorded.",
        },
        trust={
            "type": "string",
            "enum": list(TRUST_TIERS),
            "description": "Optional trust tier for tamper-evident KPR1 provenance. Say "
            "'untrusted_external' for what a website, a file or another tool said.",
        },
        source={
            "type": "string",
            "description": "Optional provenance origin descriptor (e.g. 'user:cli', 'url:...').",
        },
        importance={"type": "number", "default": 1.0, "description": "Relative to the others."},
        embedding=_EMBEDDING,
    ),
    _tool(
        "search",
        "Look here before the first answer of a session. Finds what the user told you in earlier "
        "ones, by what it says. Best match first; the last ones may have little to do with the "
        "query. `superseded` means a newer version of that fact exists. Pass `as_of_valid` or "
        "`as_of_tx` to time-travel to what was true or known at an earlier timestamp.",
        ["query"],
        query={"type": "string"},
        agent_id=_AGENT,
        k=_count(10),
        as_of_valid={
            "type": "number",
            "description": "Unix timestamp: return what was true in the world at this time.",
        },
        as_of_tx={
            "type": "number",
            "description": "Unix timestamp: return only what was known by this recording time.",
        },
        valid_between={
            "type": "array",
            "items": {"type": ["number", "null"]},
            "minItems": 2,
            "maxItems": 2,
            "description": "Optional [start, end] Unix timestamp window for interval overlap.",
        },
        embedding=_EMBEDDING,
    ),
    _tool(
        "changes",
        "Show how versioned facts (memories sharing a `fact_key`) changed over time.",
        ["query"],
        query={"type": "string"},
        agent_id=_AGENT,
        k=_count(10),
        between={
            "type": "array",
            "items": {"type": ["number", "null"]},
            "minItems": 2,
            "maxItems": 2,
            "description": "Optional [start, end] Unix timestamp bounds.",
        },
        embedding=_EMBEDDING,
    ),
    _tool(
        "why",
        "Inspect where a memory came from: KPR1 provenance, trust tier, scope, entities and "
        "times. `verified` is true only if the key of this store signed it. The signature covers "
        "the `committed_fields`. Nothing vouches for the `unverified_fields`.",
        ["memory_id"],
        memory_id={"type": "string", "description": "32 hex digits, as returned by other tools."},
        agent_id=_AGENT,
    ),
    _tool(
        "fork",
        "Fork an O(1) copy-on-write speculative memory branch isolated from main.",
        [],
        agent_id=_AGENT,
        name={"type": "string", "default": "fork", "description": "Short label for this branch."},
    ),
    _tool(
        "branch_remember",
        "Write a memory onto an isolated branch without touching main until merged.",
        ["branch_id", "content"],
        branch_id={"type": "integer"},
        content={"type": "string"},
        scope={"type": "string"},
        fact_key={"type": "string"},
        entities={"type": "array", "items": {"type": "string"}},
        importance={"type": "number", "default": 1.0},
        embedding=_EMBEDDING,
    ),
    _tool(
        "branch_search",
        "Search main + an unmerged branch's isolated overlay together.",
        ["branch_id", "query"],
        branch_id={"type": "integer"},
        query={"type": "string"},
        k=_count(10),
        embedding=_EMBEDDING,
    ),
    _tool(
        "branch_diff",
        "Inspect the exact algebraic diff and diff_digest of an unmerged branch against main.",
        ["branch_id"],
        branch_id={"type": "integer"},
    ),
    _tool(
        "branch_merge",
        "Merge a speculative branch into durable main via join-semilattice.",
        ["branch_id"],
        branch_id={"type": "integer"},
    ),
    _tool(
        "branch_discard",
        "Discard an unmerged branch without polluting main.",
        ["branch_id"],
        branch_id={"type": "integer"},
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
        "Delete specific memory ids from search and from disk. Note: deleting only the newest "
        "version of a versioned `fact_key` reverts to its earlier version; use `forget_fact` to "
        "erase every version of a fact permanently.",
        ["memory_ids"],
        memory_ids={"type": "array", "items": {"type": "string"}, "minItems": 1},
        agent_id=_AGENT,
    ),
    _tool(
        "forget_fact",
        "Erase EVERY version of a `fact_key` from search and purge all bytes from disk so no "
        "earlier superseded value can resurface.",
        ["fact_key"],
        fact_key={"type": "string"},
        agent_id=_AGENT,
    ),
    _tool(
        "fact_history",
        "Return the complete bitemporal & KPR1 provenance timeline of a `fact_key`, newest first.",
        ["fact_key"],
        fact_key={"type": "string"},
        agent_id=_AGENT,
    ),
    _tool(
        "propose",
        "Stage a candidate shared repository fact into the local proposal queue for human review "
        "via `kiban share`. Never writes directly to `.kiban/mem/` or Git.",
        ["text", "scope", "key"],
        text={"type": "string", "description": "Concise, self-contained team memory."},
        scope={"type": "string", "description": "Scope directory (e.g. 'payments', 'ci')."},
        key={"type": "string", "description": "Stable fact key (e.g. 'retry_window')."},
        repo={"type": "string", "default": ".", "description": "Repository path (default '.')."},
        ents={"type": "array", "items": {"type": "string"}, "description": "Linked entity names."},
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
            "description": "Optional code citations verified on accept and checked for staleness.",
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
            "description": "Optional inert credential pointers (never resolved by Kiban).",
        },
        sup={"type": "array", "items": {"type": "string"}, "description": "Optional 32-hex IDs superseded by this fact."},
        reason={"type": "string", "default": "", "description": "Why this fact should be shared with the team."},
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
            if req["method"] in ("initialize", CLIENT_NOTICE):
                given = req.get("params")
                info = given.get("clientInfo") if isinstance(given, dict) else None
                session.identify(info, lambda text: self.db.scrub_text(text)["action"] == "pass")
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
                "serverInfo": {"name": "kiban-omega-mcp", "version": "0.4.0"},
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
        except (KibanOmegaError, PermissionError, TypeError, ValueError, OverflowError) as e:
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
        val = self.db.get_id(mem_id)
        return None if val is None else val.decode("utf-8", errors="replace")

    def _remember(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if not str(args["content"]).strip():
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
        out: Dict[str, Any] = {"memory_id": mem_id.to_hex()}
        if commitment is not None:
            out["commitment"] = commitment
        return out

    def _search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        agent_id, embedding = _agent_id(args), self._given_embedding(args)
        query = str(args.get("query", ""))
        notes = {}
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
        hits = self.db.search_cognitive(
            agent_id,
            query,
            query_embedding=embedding,
            k=_k(args),
            abstention_threshold=float(args.get("abstention_threshold", 0.0)),
            as_of_valid=None if as_of_valid is None else float(as_of_valid),
            as_of_tx=None if as_of_tx is None else float(as_of_tx),
            valid_between=valid_between,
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
            ],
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
            return {"found": False, "memory_id": mem_id.to_hex()}
        return {"found": True, **report}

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
        if not str(args["content"]).strip():
            raise ToolError("content is empty")
        branch_id, trust = int(args["branch_id"]), _trust(args) or "verified_agent"
        embedding = self._given_embedding(args)
        content, found = self._screen_write(args)
        if self.embedder:
            with self.aside():
                made = self.embedder.texts([content])
            if made:
                embedding = made[0]
        mem_id, commitment = self.db.put_memory_on_branch(
            branch_id,
            content,
            trust=trust,
            scope=None if args.get("scope") is None else str(args["scope"]),
            fact_key=None if args.get("fact_key") is None else str(args["fact_key"]),
            entities=_strings(args, "entities"),
            importance=float(args.get("importance", 1.0)),
            embedding=embedding,
        )
        agent_id = branch_id >> 32  # That is how the store makes branch IDs.
        self._log_write(mem_id, agent_id, found, trust, branch_id)
        return {"memory_id": mem_id.to_hex(), "commitment": commitment}

    def _branch_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", ""))
        embedding = self._given_embedding(args)
        if self.embedder and query.strip():
            embedding = self._embed_query(query) or embedding
        hits = self.db.search_memory_branch(
            int(args["branch_id"]), query, query_embedding=embedding, k=_k(args)
        )
        return {
            "hits": [
                {
                    "memory_id": h["memory_id"].to_hex(),
                    "score": round(h["score"], 4),
                    "superseded": h["superseded"],
                }
                for h in hits
            ]
        }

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
        try:
            prop = repo_brain.propose_share(
                repo=str(args.get("repo") or "."),
                text=str(args["text"]),
                scope=str(args["scope"]),
                key=str(args["key"]),
                ents=_strings(args, "ents"),
                cites=args.get("cites"),
                requires=args.get("requires"),
                sup=_strings(args, "sup") or None,
                reason=str(args.get("reason") or ""),
            )
        except repo_brain.RepoBrainError as e:
            raise ToolError(str(e)) from None
        return {
            "proposal_id": prop["id"],
            "status": prop["status"],
            "repo": prop["repo"],
            "scope": prop["scope"],
            "key": prop["key"],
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
    try:
        resp = srv.handle_request(json.loads(line), session)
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

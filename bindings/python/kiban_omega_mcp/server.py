"""Stdio JSON-RPC 2.0 MCP server for Kiban-Omega with Light-Cone `output_gate()`."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

from kiban_omega import CausalTokenVec, KibanOmega, MemoryId

TOOLS = [
    {
        "name": "remember",
        "description": "Store an agent memory with Light-Cone durability and time-invariant decay importance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "integer"},
                "content": {"type": "string"},
                "importance": {"type": "number", "default": 1.0},
            },
            "required": ["agent_id", "content"],
        },
    },
    {
        "name": "recall_by_id",
        "description": "Zero-index O(1) recall by 128-bit hex MemoryId.",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "top_important",
        "description": "O(1) time-invariant decay-ranked top-K memories for an agent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "integer"},
                "k": {"type": "integer", "default": 10},
            },
            "required": ["agent_id"],
        },
    },
    {
        "name": "recent_for_agent",
        "description": "O(1) most recent K memories for an agent from the Query Crystal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "integer"},
                "k": {"type": "integer", "default": 10},
            },
            "required": ["agent_id"],
        },
    },
    {
        "name": "sync",
        "description": "Force synchronous durability barrier across all WAL lanes.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "stats",
        "description": "Return Kiban-Omega storage, dedup WA, and parity-healing statistics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class KibanOmegaMcpServer:
    """Handles MCP JSON-RPC requests, gating outbound replies through `output_gate()`."""

    def __init__(self, db: KibanOmega) -> None:
        self.db = db
        self.causal = CausalTokenVec()

    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "kiban-omega-mcp", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            payload = self._dispatch_tool(name, args)
            # Light-Cone External Synchrony: ensure all causal writes are durable
            # before releasing any outbound MCP tool response!
            self.db.output_gate(self.causal)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"},
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "remember":
            agent_id = int(args["agent_id"])
            content = str(args["content"]).encode("utf-8")
            importance = float(args.get("importance", 1.0))
            mem_id, tok = self.db.put_new(agent_id, content, importance=importance)
            self.causal.record(tok)
            return {
                "memory_id": mem_id.to_hex(),
                "lane_id": tok.lane_id,
                "lsn": tok.lsn,
            }
        if name == "recall_by_id":
            mem_id = MemoryId.from_hex(str(args["memory_id"]))
            val = self.db.get_id(mem_id)
            return {"found": val is not None, "content": val.decode("utf-8") if val else None}
        if name == "top_important":
            entries = self.db.top_important(int(args["agent_id"]), int(args.get("k", 10)))
            return {
                "entries": [
                    {"rank": e.rank_or_score, "stamp": e.stamp, "locator": e.locator}
                    for e in entries
                ]
            }
        if name == "recent_for_agent":
            entries = self.db.recent_for_agent(int(args["agent_id"]), int(args.get("k", 10)))
            return {
                "entries": [
                    {"score": e.rank_or_score, "stamp": e.stamp, "locator": e.locator}
                    for e in entries
                ]
            }
        if name == "sync":
            self.db.sync_all()
            return {"synced": True}
        if name == "stats":
            return self.db.stats()
        if name == "remember_cognitive":
            agent_id = int(args["agent_id"])
            text = str(args["content"])
            embedding = [float(x) for x in args.get("embedding", [])]
            entities = [str(e) for e in args.get("entities", [])]
            decay_lambda = float(args.get("lambda", 1e-5))
            importance = float(args.get("importance", 1.0))
            ts_secs = args.get("ts_secs")
            fact_key = args.get("fact_key")
            mem_id, tok = self.db.put_memory_cognitive(
                agent_id,
                text,
                embedding=embedding,
                entities=entities,
                decay_lambda=decay_lambda,
                importance=importance,
                ts_secs=float(ts_secs) if ts_secs is not None else None,
                fact_key=str(fact_key) if fact_key is not None else None,
            )
            self.causal.record(tok)
            return {
                "memory_id": mem_id.to_hex(),
                "lane_id": tok.lane_id,
                "lsn": tok.lsn,
            }
        if name == "search_cognitive":
            agent_id = int(args["agent_id"])
            query_text = str(args.get("query", ""))
            embedding = [float(x) for x in args.get("embedding", [])]
            k = int(args.get("k", 10))
            abstention = float(args.get("abstention_threshold", 0.0))
            hits = self.db.search_cognitive(
                agent_id,
                query_text,
                query_embedding=embedding,
                k=k,
                abstention_threshold=abstention,
            )
            return {
                "hits": [
                    {
                        "memory_id": h["memory_id"].to_hex(),
                        "score": h["score"],
                        "superseded": h["superseded"],
                    }
                    for h in hits
                ]
            }
        raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    db_dir = os.environ.get("KIBAN_OMEGA_DIR", "./kiban_omega_mcp_data")
    with KibanOmega(db_dir) as db:
        srv = KibanOmegaMcpServer(db)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            resp = srv.handle_request(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()

"""End-to-end Python + MCP tests for Kiban-Omega."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kiban_omega import CausalTokenVec, KibanOmega, MemoryId
from kiban_omega_mcp.server import KibanOmegaMcpServer


class TestKibanOmegaPythonAndMcp(unittest.TestCase):
    def test_put_get_crystals_reopen_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            saved_ids = []
            with KibanOmega(tmp, num_lanes=2) as db:
                causal = CausalTokenVec()
                for i in range(12):
                    payload = f"agent-memory-{i}: important fact".encode("utf-8")
                    mid, tok = db.put_new(7, payload, importance=1.0 + i, ts_secs=1000.0 + i)
                    causal.record(tok)
                    saved_ids.append((mid, payload))

                db.output_gate(causal)
                for mid, payload in saved_ids:
                    self.assertEqual(db.get_id(mid), payload)

                top = db.top_important(7, k=5)
                rec = db.recent_for_agent(7, k=5)
                self.assertEqual(len(top), 5)
                self.assertEqual(len(rec), 5)
                self.assertTrue(db.compact())
                st = db.stats()
                self.assertEqual(st["logical_writes"], 12)

            # Reopen from disk and verify 100% persistence of MemoryIds & crystals!
            with KibanOmega(tmp, num_lanes=2) as db2:
                for mid, payload in saved_ids:
                    self.assertEqual(db2.get_id(mid), payload)
                self.assertEqual(len(db2.top_important(7, k=5)), 5)
                self.assertEqual(len(db2.recent_for_agent(7, k=5)), 5)

    def test_mcp_server_tool_loop_with_output_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                srv = KibanOmegaMcpServer(db)

                init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                self.assertEqual(init["result"]["serverInfo"]["name"], "kiban-omega-mcp")

                rem = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "remember",
                            "arguments": {
                                "agent_id": 42,
                                "content": "User prefers Rust 2024 and zero stubs.",
                                "importance": 9.5,
                            },
                        },
                    }
                )
                rem_data = json.loads(rem["result"]["content"][0]["text"])
                mid_hex = rem_data["memory_id"]
                self.assertEqual(len(mid_hex), 32)
                self.assertEqual(MemoryId.from_hex(mid_hex).to_hex(), mid_hex)

                rec = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "recall_by_id",
                            "arguments": {"memory_id": mid_hex},
                        },
                    }
                )
                rec_data = json.loads(rec["result"]["content"][0]["text"])
                self.assertTrue(rec_data["found"])
                self.assertEqual(rec_data["content"], "User prefers Rust 2024 and zero stubs.")

                top = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "top_important", "arguments": {"agent_id": 42, "k": 5}},
                    }
                )
                top_data = json.loads(top["result"]["content"][0]["text"])
                self.assertEqual(len(top_data["entries"]), 1)

                # Phase V3 Cognitive MCP tools (remember_cognitive + search_cognitive)
                c1 = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "remember_cognitive",
                            "arguments": {
                                "agent_id": 42,
                                "content": "Alice works on Project Nebula in Zurich.",
                                "embedding": [1.0, 0.0, 0.0, 0.0],
                                "entities": ["Alice", "Project Nebula", "Zurich"],
                                "fact_key": "alice:city",
                                "ts_secs": 100.0,
                            },
                        },
                    }
                )
                c1_id = json.loads(c1["result"]["content"][0]["text"])["memory_id"]
                srch = srv.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "search_cognitive",
                            "arguments": {
                                "agent_id": 42,
                                "query": "Alice Zurich",
                                "embedding": [1.0, 0.0, 0.0, 0.0],
                                "k": 5,
                            },
                        },
                    }
                )
                srch_hits = json.loads(srch["result"]["content"][0]["text"])["hits"]
                self.assertEqual(srch_hits[0]["memory_id"], c1_id)
                self.assertFalse(srch_hits[0]["superseded"])


if __name__ == "__main__":
    unittest.main()

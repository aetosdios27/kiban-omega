"""The reference memory server of the MCP project, under the history of mcp_cut.py.

A save is one `create_entities` call, so it is all or nothing. The versions of a fact are
entities of their own, because this server has no notion of a fact that changes.
"""
import os
import re

import mcp_cut
from mcp_cut import CLIENTS, text


class Reference(mcp_cut.Client):
    command = ["/node/node", "/node/node_modules/@modelcontextprotocol/server-memory/dist/index.js"]

    def env(self, db):
        os.makedirs(db, exist_ok=True)
        return {"MEMORY_FILE_PATH": db + "/memory.json"}

    def save(self, t, notes):
        r = self.call("create_entities", entities=[
            {"name": n, "entityType": mcp_cut.fact(n) or "note", "observations": [text(n)]} for n in notes])
        assert len(r["entities"] if isinstance(r, dict) else r) == len(notes), r

    def forget(self, t, notes, key):
        r = self.rpc("tools/call", name="delete_entities", arguments={"entityNames": notes})
        assert not r.get("isError"), r

    def graph(self):
        return self.call("read_graph")["entities"]

    def sync(self):
        os.sync()  # It has no such tool.

    def newest(self, t):
        return max((int(m[1]) for e in self.graph() if (m := re.match(rf"note{t}x(\d+)", e["name"]))), default=0)

    def has(self, t, notes):
        there = {e["name"] for e in self.graph()}
        return [n for n in notes if n in there]

    @staticmethod
    def prepare(db):
        os.makedirs(db, exist_ok=True)

    def check(self, db, t, live, rng):
        for name in {*live[-20:], *rng.sample(live, min(len(live), 10))}:
            found = self.call("open_nodes", names=[name])["entities"]
            assert [e["observations"] for e in found] == [[text(name)]], f"LOST: open_nodes does not find {name}"

    @staticmethod
    def everything(db):
        client, got = Reference(db), {t: [] for t in range(CLIENTS)}
        for e in client.graph():
            got[int(re.match(r"note(\d+)x", e["name"])[1])] += e["observations"]
        client.close()
        return got


mcp_cut.main(Reference)

"""The part of tools/powercut that tests the MCP server, inside the virtual machine.

mcp_cut.py write <db> <ack device>           runs until the power goes
mcp_cut.py verify <db> <ack device> <slot>   exits with 0 if all is well

Four clients each start an MCP server of their own on one store, as four sessions of an MCP
client do. Client `t` runs a fixed history under agent id `t`. Step `i` saves note `i`, or the
three notes of a branch which it then merges. Some steps then forget an older note, or every
version of a fact. When a reply arrives, and only then, the client writes to the ack device that
it has. So each reply is a promise, and at most one request per client is without a reply when
the power goes.

A small server stands in for the embedding model. It gives `ask0x12` the vector of `note0x12`, so
a search for the first can find the second by its vector only: they have no word in common.
"""
import http.server
import json
import mmap
import os
import random
import re
import struct
import subprocess
import sys
import threading
import time

CLIENTS = 4
FACTS = 10
DIMS = 64
MODEL_PORT = 11500
WORDS = "disk page river stone copper lamp field winter paper engine harbor glass".split()


def names(t, i):
    """The notes that step `i` saves: all of them or none."""
    return [f"note{t}x{i}p{k}" for k in range(3)] if i % 11 == 0 else [f"note{t}x{i}"]


def text(name):
    rng = random.Random(name)
    return f"{name} was learned in this step " + " ".join(rng.choices(WORDS, k=rng.randrange(60)))


def fact(name):
    """A third of the single notes are versions of a fact."""
    client, step = map(int, re.match(r"note(\d+)x(\d+)", name).groups())
    if "p" in name or step % 3:
        return None
    return f"fact/{random.Random(client << 40 | step).randrange(FACTS)}"


def forgets(t, i, live):
    """The notes that step `i` forgets after it has saved its own, and the fact if they are one."""
    if i % 7 == 0:
        return [n for n in names(t, i - 3) if n in live], None
    if i % 40 == 0:
        key = f"fact/{i // 40 % FACTS}"
        return [n for n in live if fact(n) == key], key
    return [], None


def replay(t, last):
    """What there has to be once step `last` has saved its notes, and once it has also forgotten."""
    live = {}
    for i in range(1, last + 1):
        live.update(dict.fromkeys(names(t, i)))
        saved = list(live)
        for name in forgets(t, i, live)[0]:
            del live[name]
    return (saved, list(live)) if last else ([], [])


class Client:
    command = [sys.executable, "-m", "kiban_omega_mcp"]

    def __init__(self, db, **env):
        self.p = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**os.environ, **self.env(db), **env}
        )
        self.id, self.ids = 0, {}
        self.rpc("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo={"name": "cut", "version": "1"})
        self.send(method="notifications/initialized")

    def env(self, db):
        return {"KIBAN_OMEGA_DIR": db}

    def send(self, **message):
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
        self.p.stdin.flush()

    def rpc(self, method, **params):
        self.id += 1
        self.send(id=self.id, method=method, params=params)
        while line := self.p.stdout.readline():
            reply = json.loads(line)
            if reply.get("id") == self.id:
                return reply["result"]
        raise EOFError("the MCP server went away")

    def call(self, tool, **args):
        result = self.rpc("tools/call", name=tool, arguments=args)
        content = result["content"][0]["text"]
        assert not result.get("isError"), f"{tool}: {content}"
        return json.loads(content)

    def close(self):
        self.p.stdin.close()
        self.p.wait(20)

    # What a memory server has to be able to do.

    def save(self, t, notes):
        if len(notes) == 1:
            key = {"fact_key": fact(notes[0])} if fact(notes[0]) else {}
            made = self.call("remember", content=text(notes[0]), agent_id=t, **key)
            assert made["indexing"] == "semantic", made
            self.ids[notes[0]] = made["memory_id"]
            return
        branch = self.call("fork", agent_id=t)["branch_id"]
        for name in notes:
            self.call("branch_remember", branch_id=branch, content=text(name))
        self.call("branch_merge", branch_id=branch)

    def forget(self, t, notes, key):
        if key:
            self.call("forget_fact", agent_id=t, fact_key=key)
            return
        ids = [self.ids.get(n) or self.find(t, n)["memory_id"] for n in notes]
        assert len(self.call("forget", memory_ids=ids, agent_id=t)["forgotten"]) == len(ids)

    def sync(self):
        self.call("sync")

    def newest(self, t):
        entries = self.call("recent", agent_id=t, k=1)["entries"]
        return int(re.match(r"note\d+x(\d+)", entries[0]["content"])[1]) if entries else 0

    def has(self, t, notes):
        return [n for n in notes if self.find(t, n)]

    def find(self, t, name):
        """The hit for a note, wherever it ranks. A replaced version ranks below newer notes."""
        hits = self.call("search", query=name, agent_id=t, k=50, include_superseded=True, max_tokens=50000)["hits"]
        return next((h for h in hits if h["content"] == text(name)), None)

    def first(self, t, query):
        """The first hit of a search as a model would make it."""
        hits = self.call("search", query=query, agent_id=t, k=1)["hits"]
        return hits[0]["content"] if hits else None

    @staticmethod
    def prepare(db):
        """Closes the store once, which leaves a checkpoint for the power cut to find."""
        client = Client(db, KIBAN_OMEGA_MCP_IDLE_SECS="0.05")
        client.close()
        open_store(db).close()

    def check(self, db, t, live, rng):
        """Everything the server says about these notes."""
        latest = {fact(n): n for n in live}
        current = [n for n in live if not fact(n) or latest[fact(n)] == n]
        for name in {*current[-60:], *rng.sample(current, min(len(current), 40))}:
            for query in name, name.replace("note", "ask"):
                if self.first(t, query) != text(name):
                    hits = self.call("search", query=query, agent_id=t, k=3)["hits"]
                    hits = [(h["content"].split()[0], h["score"], h["signals"]) for h in hits]
                    raise AssertionError(f"LOST: a search for {query} finds {hits}, there: {bool(self.find(t, name))}")
        for key in {fact(n) for n in live} - {None}:
            versions = self.call("fact_history", agent_id=t, fact_key=key)["versions"]
            expected = [text(n) for n in reversed(live) if fact(n) == key]
            assert [v["safe_text"] for v in versions] == expected, f"WRONG: versions of {key} for client {t}"
            current = [v["safe_text"] for v in versions if not v["superseded"]]
            assert current == expected[:1], f"WRONG: {key} of client {t} has {len(current)} current versions"

    @staticmethod
    def everything(db):
        """Every note in the store, read without the server. Each has to have its vector."""
        got = {t: [] for t in range(CLIENTS)}
        with open_store(db) as store:
            for agent, memory_id, dims in store.embedding_dims():
                note = store.get_id(memory_id).decode()
                assert dims == DIMS, f"LOST: the vector of {note[:20]}"
                got[agent].append(note)
        return got


def open_store(db):
    from kiban_omega import KibanOmega

    for _ in range(400):
        try:
            return KibanOmega(db)
        except Exception as e:
            why = e
            time.sleep(0.05)  # The server's host is still closing it.
    raise AssertionError(f"cannot open the store: {why}")


class Model(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def do_POST(self):
        texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        vectors = []
        for t in texts:
            about = re.search(r"(?:note|ask)(\d+x\d+(?:p\d)?)", t)
            rng = random.Random(about[1] if about else t)
            vectors.append([rng.gauss(0, 1) for _ in range(DIMS)])
        body = json.dumps({"embeddings": vectors}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def start_model():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", MODEL_PORT), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ.update(KIBAN_EMBED_MODEL="stand-in", KIBAN_EMBED_URL=f"http://127.0.0.1:{MODEL_PORT}")


def write(kind, db, acks):
    print("opening", flush=True)
    kind.prepare(db)
    clients = [kind(db) for _ in range(CLIENTS)]
    print("writing", flush=True)
    device = os.open(acks, os.O_WRONLY | os.O_DIRECT)

    def run(t, client):
        sector = mmap.mmap(-1, 4096)  # aligned, as O_DIRECT needs

        def ack(value):
            sector[:8] = struct.pack("<Q", value)
            assert os.pwritev(device, [memoryview(sector)[:512]], t * 512) == 512

        last = client.newest(t)
        if last and not client.has(t, names(t, last)):
            client.save(t, names(t, last))  # It was only half there, see `verify`.
        if last:  # It may be there without a reply, and without having reached the disk.
            client.sync()
            ack(2 * last)
        live = dict.fromkeys(replay(t, last)[0])
        pace = random.Random(t)
        for i in range(max(last, 1), 1 << 60):
            if "PACED" in os.environ:
                time.sleep(pace.uniform(0.5, 1.5))
            if i > last:
                client.save(t, names(t, i))
                live.update(dict.fromkeys(names(t, i)))
                ack(2 * i)
            gone, key = forgets(t, i, live)
            # The power may have gone before or while the last step forgot.
            if gone and (i > last or (gone := client.has(t, gone))):
                client.forget(t, gone, key)
                ack(2 * i + 1)
            for name in forgets(t, i, live)[0]:
                del live[name]

    def guarded(*args):
        try:
            run(*args)
        except BaseException as e:
            print("client failed:", repr(e), flush=True)
            os._exit(1)

    threads = [threading.Thread(target=guarded, args=a) for a in enumerate(clients)]
    [x.start() for x in threads]
    [x.join() for x in threads]


def verify(kind, db, acks, slot):
    with open(acks, "rb") as f:
        f.seek(slot * 512)
        acked = struct.unpack(f"<{CLIENTS}Q", f.read(8 * CLIENTS))
    client = kind(db)
    print("NEWEST", *(client.newest(t) for t in range(CLIENTS)), flush=True)
    want, steps, confirmed, half = {}, 0, 0, 0
    for t, ack in enumerate(acked):
        step, forgot = ack // 2, ack % 2
        n = client.newest(t)
        assert n >= step, f"LOST: client {t} is at step {n}, but {step} was confirmed"
        assert n <= step + 1, f"WRONG: client {t} is at step {n}, but was only at {step}"
        saved, live = replay(t, n)
        if n and not (n == step and forgot):
            # Forgetting was not confirmed, so any of these may still be there.
            kept = client.has(t, [name for name in saved if name not in live])
            live = [name for name in saved if name in live or name in kept]
        if n > step and not client.has(t, names(t, n)):
            # Its text is there, but not its search record, which is written after it. Nobody was
            # told that this note is saved, but `recent` shows it and no search ever finds it.
            half += 1
            live = [name for name in live if name not in names(t, n)]
        want[t] = live
        steps += n
        confirmed += sum(int(re.match(r"note\d+x(\d+)", name)[1]) <= step for name in live)
        client.check(db, t, live, random.Random(slot))
    client.close()
    # The searches above are a sample. This is every note in the store.
    for t, got in kind.everything(db).items():
        expected = {text(name) for name in want[t]}
        lost, back = expected - set(got), set(got) - expected
        assert not lost, f"LOST: {len(lost)} notes of client {t}, such as {min(lost)[:20]}"
        assert not back and len(got) == len(expected), f"WRONG: client {t} has {len(got)} notes, not {len(expected)}, such as {min(back, default='')[:20]}"
    print(f"steps {steps} memories {sum(map(len, want.values()))} confirmed {confirmed} half {half}")


def main(kind):
    try:
        start_model()
        if sys.argv[1] == "write":
            write(kind, *sys.argv[2:4])
        else:
            verify(kind, *sys.argv[2:4], int(sys.argv[4]))
    except Exception as e:
        sys.exit(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main(Client)

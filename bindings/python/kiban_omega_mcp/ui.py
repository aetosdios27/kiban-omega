"""Local, self-contained browser inspector for an open Kiban store."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import socketserver
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from kiban_omega import KibanOmega, KibanOmegaError, MemoryId

from .shared import LOCK


class StoreInUse(Exception):
    """Another process has the store open."""


@contextlib.contextmanager
def store_lock(store_dir):
    """Hold the lock of the MCP host: only one process may have a store open."""
    import fcntl

    os.makedirs(store_dir, exist_ok=True)
    with open(os.path.join(store_dir, LOCK), "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StoreInUse from None
        lock.truncate(0)
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        yield


def _js_safe(value):
    """Turn integers that JavaScript would round into strings.

    A branch ID holds the agent ID in its upper half. Rounded, it can name another branch.
    """
    if isinstance(value, dict):
        return {key: _js_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_js_safe(item) for item in value]
    return str(value) if type(value) is int and abs(value) >= 2**53 else value


def _integer(value, maximum, minimum=0):
    # ctypes would silently wrap an out-of-range agent or branch ID.
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        value = int(value)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError
    return value


def _timestamp(value):
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError
    return number


def _fact_key(params):
    key = params.get("fact_key")
    # Fact keys cross the FFI as NUL-terminated strings. Never truncate a deletion.
    if not isinstance(key, str) or not key.strip() or "\0" in key:
        raise ValueError
    return key


class KibanUiServer(ThreadingHTTPServer):
    """The caller owns the database. Close the server before closing the handle."""

    daemon_threads = False  # server_close waits for outstanding database calls

    def __init__(self, db: KibanOmega, store_dir: str, port: int = 0, agent_id: int = 0,
                 secret_guard: str = "redact"):
        """``secret_guard`` is the mode that ``db`` was opened with. It is only displayed."""
        self.db = db
        self.store_dir = str(store_dir)
        self.secret_guard = secret_guard
        self.token = secrets.token_hex(32)
        self.lock = threading.Lock()
        self.page = _PAGE.replace("__TOKEN__", self.token).replace(
            "__AGENT__", str(_integer(agent_id, 2**32 - 1))
        ).encode()
        super().__init__(("127.0.0.1", _integer(port, 65535)), _Handler)
        self.url = f"http://127.0.0.1:{self.server_port}"

    def server_bind(self):
        # HTTPServer.server_bind also looks up the host name, which can take seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def _content(self, mid):
        raw = self.db.get_id(mid)
        return None if raw is None else raw.decode("utf-8", errors="replace")

    def _search(self, agent, params, changes):
        k = _integer(params.get("k", 20), 200, 1)
        query = params.get("q", "")
        if changes:
            rows = self.db.search_cognitive_changes(agent, query, k=k)
            return {"changes": [
                {
                    "before": row["before"].to_hex(),
                    "after": row["after"].to_hex(),
                    "before_content": self._content(row["before"]),
                    "after_content": self._content(row["after"]),
                    "changed_at": row["changed_at"],
                    "drift": None if row["drift"] is None else round(row["drift"], 4),
                    "score": round(row["score"], 4),
                }
                for row in rows
            ]}
        valid = _timestamp(params.get("as_of_valid"))
        tx = _timestamp(params.get("as_of_tx"))
        if query.strip() or valid is not None or tx is not None:
            hits = self.db.search_cognitive(agent, query, k=k, as_of_valid=valid, as_of_tx=tx)
        else:
            hits = [
                {"memory_id": mid, "score": None, "superseded": self.db.is_superseded(agent, mid)}
                for entry in self.db.recent_for_agent(agent, k=k)
                if (mid := self.db.memory_id_at(entry.locator)) is not None
            ]
        return {"hits": [
            {
                "memory_id": hit["memory_id"].to_hex(),
                "content": self._content(hit["memory_id"]),
                "score": None if hit["score"] is None else round(hit["score"], 4),
                "superseded": hit["superseded"],
            }
            for hit in hits
        ]}

    def read(self, path, params):
        agent = _integer(params.get("agent_id", 0), 2**32 - 1)
        if path == "/api/stats":
            # recent_for_agent is a bounded index. Count all retained searchable versions.
            live = sum(owner == agent for owner, _, _ in self.db.embedding_dims())
            return {
                "store_dir": self.store_dir, "agent_id": agent, "live_memories": live,
                "active_branches": len(self.db.list_memory_branches(agent)),
                "secret_guard": self.secret_guard, "stats": self.db.stats(),
            }
        if path in ("/api/search", "/api/changes"):
            return self._search(agent, params, path == "/api/changes")
        if path == "/api/why":
            value = params.get("memory_id", "")
            if not re.fullmatch(r"[0-9a-fA-F]{32}", value):
                raise ValueError
            report = self.db.blame_memory(agent, MemoryId.from_hex(value))
            if report is None:
                raise KeyError
            return report
        if path == "/api/fact-history":
            key = _fact_key(params)
            return {"fact_key": key, "versions": self.db.fact_history(agent, key)}
        if path == "/api/branches":
            return {"branches": self.db.list_memory_branches(agent)}
        if path == "/api/branch-diff":
            return self.db.diff_memory_branch(_integer(params.get("branch_id"), 2**64 - 1, 1))
        raise KeyError

    def write(self, path, params):
        agent = _integer(params.get("agent_id", 0), 2**32 - 1)
        if path == "/api/forget-fact":
            key = _fact_key(params)
            deleted = self.db.forget_fact(agent, key)
            return {"fact_key": key, "deleted": [mid.to_hex() for mid in deleted]}
        if path in ("/api/branch/merge", "/api/branch/discard"):
            bid = _integer(params.get("branch_id"), 2**64 - 1, 1)
            if "agent_id" in params:
                branches = self.db.list_memory_branches(agent)
                branch = next((b for b in branches if b["branch_id"] == bid), None)
                if branch is None:
                    raise KeyError
                if path == "/api/branch/merge" and branch["tainted"]:
                    raise PermissionError
            if path == "/api/branch/merge":
                return self.db.merge_memory_branch(bid)
            self.db.discard_memory_branch(bid)
            return {"branch_id": bid, "discarded": True}
        raise KeyError


class _Handler(BaseHTTPRequestHandler):
    server: KibanUiServer
    timeout = 3  # Browsers hold spare connections open, and closing the server waits for them.

    def log_message(self, *args):
        # The default access log includes queries and fact keys.
        pass

    def end_headers(self):
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def _send(self, status, data):
        if isinstance(data, bytes):
            mime = "text/html"
        else:
            mime = "application/json"
            data = json.dumps(_js_safe(data), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _deny(self, message):
        self._send(403, {"error": message})

    def _discard_unread_body(self):
        # Closing a connection with unread input resets it, which can lose the reply.
        # The limit keeps a client from sending forever.
        left = min(self.unread, 1 << 20)
        while left > 0 and (chunk := self.rfile.read(min(left, 65536))):
            left -= len(chunk)

    def _body(self):
        if self.headers.get_content_type() != "application/json" or "Transfer-Encoding" in self.headers:
            raise ValueError
        length = _integer(self.headers.get("Content-Length"), 65536, 1)
        self.unread = 0
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError
        return data

    def _handle(self):
        length = self.headers.get("Content-Length", "")
        self.unread = int(length) if re.fullmatch(r"[0-9]{1,9}", length) else 0
        self._reply()
        self.wfile.flush()
        self._discard_unread_body()

    def _reply(self):
        server = self.server
        # Also reject DNS rebinding: a foreign Host must never receive the token.
        if (self.headers.get("Host") != f"127.0.0.1:{server.server_port}"
                or self.headers.get("Origin", server.url) != server.url):
            return self._deny("Local requests only.")
        try:
            url = urlsplit(self.path)
            if self.command == "POST":
                token = self.headers.get("X-Kiban-Token", "")
                if not token.isascii() or not secrets.compare_digest(token, server.token):
                    return self._deny("Invalid session token. Reload the inspector.")
                params = self._body()
                dispatch = server.write
            else:
                if url.path == "/":
                    return self._send(200, server.page)
                query = parse_qs(url.query, keep_blank_values=True, errors="strict", max_num_fields=16)
                params = {key: values[0] for key, values in query.items()}
                dispatch = server.read
            with server.lock:
                result = dispatch(url.path, params)
            self._send(200, result)
        except (ValueError, RecursionError):
            self._send(400, {"error": "Invalid request parameters."})
        except KeyError:
            self._send(404, {"error": "Resource not found."})
        except PermissionError:
            self._send(403, {"error": "Branch policy denied this operation. Tainted branches cannot merge."})
        except KibanOmegaError:
            self._send(500, {"error": "Store operation failed."})

    do_GET = do_POST = _handle


def run_ui(db: KibanOmega, store_dir: str, port: int, agent_id: int, no_open: bool) -> int:
    try:
        server = KibanUiServer(db, store_dir, port, agent_id)
    except OSError as e:
        print(f"error: cannot listen on 127.0.0.1:{port}: {e.strerror}", file=sys.stderr)
        return 1
    with server:
        print(f"Kiban memory inspector at {server.url}/  (Ctrl+C to stop)", flush=True)
        try:
            if not no_open:
                # A browser in the terminal only returns when the user leaves it.
                threading.Thread(target=webbrowser.open, args=(server.url + "/",), daemon=True).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


# Only a random hex token and a validated numeric agent ID enter this document.
# All store data arrives as JSON and is displayed through textContent.
_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="kiban-token" content="__TOKEN__">
<title>Kiban · Memory inspector</title>
<style>
:root{color-scheme:dark;--base:#0b0c0e;--panel:#111316;--edge:#2a2d31;--muted:#a0a6af;
  --ember:#FF4719;--warm:#ff805c;--good:#74d6aa;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--base);color:#edf0f4;font:14px/1.55 system-ui,sans-serif}
main,header{width:min(1480px,94%);margin:auto}
header,.row,.heading,.controls,.actions,.metrics{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{padding:22px 0;border-bottom:1px solid var(--edge)}
.brand{font-size:21px;font-weight:750;letter-spacing:-1px;gap:9px}
.brand svg{color:var(--ember)}
#path{min-width:130px;flex:1;color:var(--muted);overflow-wrap:anywhere}
.metrics{gap:22px;color:var(--muted);font-size:13px}
.metrics strong{color:white;font:600 16px var(--mono);margin-right:4px}
#agent{width:9em}
main{padding:30px 0 52px}
h1,h2,p,dl{margin:0}
h1{font-size:clamp(24px,3vw,32px);font-weight:600;letter-spacing:-.04em}
h2{font-size:16px;letter-spacing:-.02em;font-weight:600}
code,.mono,.id,dt,.tag,.index,.hint,label{font:12px/1.55 var(--mono)}
.index,label,dt,.hint,.id{color:var(--muted)}
.index,dt,.tag{font-size:11px;text-transform:uppercase;letter-spacing:.07em}
.index{color:var(--warm)}
.heading{justify-content:space-between;margin-bottom:18px}
.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);gap:18px;align-items:start}
aside{display:grid;min-width:0;gap:18px}
section,dialog{min-width:0;background:var(--panel);border:1px solid var(--edge);border-radius:3px}
section{padding:20px}
input,button{font:inherit;min-width:0;border:1px solid #393d44;border-radius:2px;padding:8px 11px;
  background:#1b1e23;color:inherit}
input{background:var(--base);color:#f6f7f8;width:100%;font:14px/1.5 var(--mono)}
input::placeholder{color:#878d96}
button{font-size:13px;font-weight:550;cursor:pointer}
button:hover{background:#292d33;border-color:#585e68}
:focus-visible{outline:2px solid var(--ember);outline-offset:2px}
:disabled{opacity:.45;cursor:default}
input[type=checkbox]{width:auto;accent-color:var(--ember)}
.primary{background:var(--ember);border-color:var(--ember);color:#110904}
.primary:hover{background:#ff6c42}
.danger{color:#ff967c;background:#241716;border-color:#673629}
.danger:hover{background:#45211b}
.controls{align-items:end;gap:9px;margin-top:12px}
.controls label,.fill{flex:1;min-width:120px}
.controls input{margin-top:4px}
#q{font:16px/1.4 system-ui,sans-serif;padding:13px}
.tag{display:inline-flex;align-items:center;gap:6px;border-radius:2px;padding:3px 7px;
  border:1px solid #363a40;color:#b5bdc9;overflow-wrap:anywhere;max-width:100%}
.good{color:var(--good);border-color:#265142;background:#11231e}
.warn{color:#ff9d86;border-color:#653527;background:#291916}
.entry,.empty{border-top:1px solid var(--edge);padding:14px 0}
.entry:last-child{padding-bottom:0}
.empty{color:var(--muted);padding:24px 0 8px}
#summary{margin:24px 0 9px}
.hit{display:block;width:100%;text-align:left;background:none;border:0;padding:9px 0;
  font:14px/1.6 system-ui,sans-serif;white-space:pre-wrap;overflow-wrap:anywhere}
.hit:hover,.link:hover{background:#1a1d21;color:white}
.hit .id{display:block;margin-top:7px;overflow-wrap:anywhere}
.link{font:13px var(--mono);color:var(--warm);border:0;background:none;padding:4px 0;
  text-align:left;overflow-wrap:anywhere;white-space:pre-wrap}
.actions{gap:8px;margin-top:10px}
#versions,#branches{margin-top:16px}
.tag+.hint{margin-top:7px}
#forget{margin-top:14px}
#notice{color:var(--good);overflow-wrap:anywhere}
#notice:not(:empty){position:sticky;top:12px;z-index:1;margin:0 0 16px;padding:9px 13px;
  background:var(--panel);border:1px solid currentColor;border-radius:2px}
#notice.error{color:#ff9d86}
dialog{margin:0 0 0 auto;width:min(520px,100%);height:100dvh;max-height:100dvh;max-width:100%;
  border-radius:0;padding:24px;color:inherit;overflow-wrap:anywhere}
dialog::backdrop{background:#000a}
dt{margin:17px 0 3px}
dd{margin:0;white-space:pre-wrap;font:13px/1.6 var(--mono)}
.copy{white-space:pre-wrap;background:var(--base);border:1px solid var(--edge);border-radius:2px;
  margin:18px 0;padding:14px}
svg{flex-shrink:0}
b,.mono,.hint{overflow-wrap:anywhere}
@media(max-width:920px){.grid{grid-template-columns:1fr}.metrics{width:100%}header{gap:15px}}
@media(max-width:540px){section{padding:14px}.metrics{gap:10px}#path{flex-basis:100%}
  .controls label{min-width:95px}.row{gap:8px}main{padding-top:18px}}
</style>
</head>
<body>
<header>
  <div class="brand row">
    <svg width="26" height="26" viewBox="0 0 26 26" fill="currentColor" aria-hidden="true">
      <path d="M1 2h6v22H1zM9 12 18 2h7L15 13l10 11h-8L9 15z"/>
    </svg>Kiban
  </div>
  <code id="path"></code>
  <div class="metrics">
    <span title="All retained versions in the search index"><strong id="live">—</strong> live memories</span>
    <span><strong id="active">—</strong> active branches</span>
    <span class="tag" id="guard">Secret guard</span>
    <label>Agent ID <input id="agent" type="number" min="0" max="4294967295" required value="__AGENT__"></label>
  </div>
</header>
<main>
  <div class="heading"><h1>Memory inspector</h1><button id="refresh">Refresh</button></div>
  <p id="notice" role="status"></p>
  <div class="grid">
    <section>
      <div class="heading">
        <h2><span class="index">01 / </span>Search &amp; time travel</h2>
        <label><input type="checkbox" id="changes"> Changes</label>
      </div>
      <input id="q" type="search" aria-label="Hybrid search" placeholder="Search memories…" autocomplete="off">
      <div class="controls">
        <label>as_of_valid<input id="valid" type="number" step="any" placeholder="Now, or unix s"></label>
        <label>as_of_tx<input id="tx" type="number" step="any" placeholder="Now, or unix s"></label>
        <button id="now">Now</button>
      </div>
      <div class="hint" id="summary" aria-live="polite"></div>
      <div id="results"></div>
    </section>
    <aside>
      <section>
        <h2><span class="index">02 / </span>Fact history</h2>
        <form id="lookup" class="controls">
          <input class="fill" id="key" aria-label="Fact key" placeholder="fact_key" required autocomplete="off">
          <button class="primary">Load history</button>
        </form>
        <div id="versions"></div>
        <button class="danger" id="forget" hidden>Forget All Versions</button>
      </section>
      <section>
        <h2><span class="index">03 / </span>Branches &amp; quarantine</h2>
        <div id="branches"></div>
      </section>
    </aside>
  </div>
</main>
<dialog id="drawer" aria-labelledby="title">
  <div class="heading"><h2 id="title"></h2><button id="close" autofocus>Close</button></div>
  <div id="detail"></div>
</dialog>
<script>
'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="kiban-token"]').content;
const agent = () => $('agent').value;
const shield = document.createElementNS('http://www.w3.org/2000/svg','svg');
shield.setAttribute('viewBox','0 0 16 16');
shield.setAttribute('width','14');
shield.setAttribute('height','14');
const outline = document.createElementNS(shield.namespaceURI,'path');
outline.setAttribute('d','M8 1 14 3V7Q14 12 8 15 2 12 2 7V3Z');
outline.setAttribute('fill','currentColor');
shield.append(outline);

function node(tag, text, cls='') {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = text ?? '';
  return el;
}
function button(label, click, cls) {
  const el = node('button',label,cls);
  el.type = 'button';
  el.onclick = click;
  return el;
}
const badge = (text, tone='') => node('span',text,'tag '+tone);
const empty = text => node('p',text,'empty');
function notice(text, error=false) {
  $('notice').textContent = text;
  $('notice').classList.toggle('error',error);
}
async function api(path, params={}, write=false) {
  const data = {agent_id:agent(), ...params};
  const options = write ? {
    method:'POST', headers:{'Content-Type':'application/json','X-Kiban-Token':token},
    body:JSON.stringify(data)
  } : {};
  const url = '/api/'+path+(write ? '' : '?'+new URLSearchParams(data));
  const response = await fetch(url,options);
  const result = await response.json();
  if (!response.ok) throw Error(response.status+' · '+result.error);
  return result;
}

function when(seconds) {
  const date = new Date(seconds*1000);
  if (seconds == null || isNaN(date)) return seconds;
  return seconds+' · '+date.toISOString().slice(0,19).replace('T',' ')+' UTC';
}

// Only the newest response for a panel may replace its contents.
const requests = new Map();
async function load(id, path, params, render) {
  const target = $(id);
  const request = api(path,params);
  requests.set(id,request);
  target.replaceChildren(empty('Loading…'));
  try {
    const data = await request;
    if (requests.get(id) !== request) return;
    target.replaceChildren();
    render(target,data);
  } catch (error) {
    if (requests.get(id) === request) target.replaceChildren(empty(error.message));
  }
}
function fields(target, values) {
  const list = node('dl');
  for (const [name,value] of Object.entries(values)) {
    list.append(node('dt',name),node('dd',value === '' || value == null ? '—' : value));
  }
  target.append(list);
}
function factLink(key) {
  return button(key,() => {
    $('drawer').close();
    historyFor(key);
    $('lookup').scrollIntoView({block:'nearest'});
  },'link');
}
function showDetail(title,path,params,render) {
  $('title').textContent = title;
  $('drawer').showModal();
  $('drawer').scrollTop = 0;
  load('detail',path,params,render);
}
function why(id) {
  showDetail('kiban why · Provenance','why',{memory_id:id},(target,data) => {
    const p = data.provenance || {};
    // Only a signature that was checked with the key of this store makes it "Verified".
    const [label,kind] = {signed:['Verified','good'],mismatch:['Failed','warn'],
      key_unavailable:['Not verified, key missing','warn'],unsigned:['Unsigned',''],
    }[data.verification] || ['No provenance',''];
    const status = badge(label,kind);
    status.prepend(shield);
    const row = node('div','','row');
    row.append(status,badge(p.trust || 'No trust record',p.tainted ? 'warn' : ''));
    target.append(row,node('p',data.safe_text,'copy'));
    if (data.fact_key) target.append(node('div','Fact key','hint'),factLink(data.fact_key));
    fields(target,{memory_id:id,branch_id:p.branch_id,source:p.source,
      signer_id:p.signer_id,parent_hash:p.parent_hash,commitment:p.commitment});
    target.append(node('div','Not covered by the signature','hint'));
    fields(target,{scope:data.scope,entities:data.entities.join(', '),
      valid_from:when(data.valid_from),valid_to:when(data.valid_to),tx_time:when(data.tx_time)});
  });
}
function hit(id,text) {
  const el = button(text ?? 'Unavailable',() => why(id),'hit');
  el.append(node('span',id+'  ↗','id'));
  return el;
}
let timer;
function search() {
  clearTimeout(timer);
  const changes = $('changes').checked;
  const params = {q:$('q').value,k:20};
  if (!changes) Object.assign(params,{as_of_valid:$('valid').value,as_of_tx:$('tx').value});
  const blank = !params.q.trim();
  const travel = !!(params.as_of_valid || params.as_of_tx);
  $('summary').textContent = changes ? 'Changes' : travel ? 'As of that time' :
    blank ? 'Recent memories' : 'Search results';
  if (blank && (changes || travel)) {
    // The engine ranks both by the query, so without one it finds nothing.
    requests.delete('results');
    $('results').replaceChildren(empty(changes ? 'Type a search to see what changed about it.' :
      'Type a search to see what was known about it then.'));
    return;
  }
  load('results',changes ? 'changes' : 'search',params,(target,data) => {
    const rows = data.changes || data.hits;
    $('summary').textContent += ' · '+rows.length;
    if (!rows.length) target.append(empty(changes ? 'No matching changes.' : 'No matching memories.'));
    for (const row of rows) {
      const entry = node('div','','entry');
      if (changes) {
        entry.append(node('div','Before · changed '+when(row.changed_at),'hint'),hit(row.before,row.before_content),
          node('div','After','hint'),hit(row.after,row.after_content));
      } else {
        if (row.superseded) entry.append(badge('Superseded'));
        if (row.score != null) entry.append(node('span',' Score '+row.score.toFixed(4),'hint'));
        entry.append(hit(row.memory_id,row.content));
      }
      target.append(entry);
    }
  });
}
function clearHistory() {
  requests.delete('versions');
  $('versions').replaceChildren();
  $('forget').hidden = true;
}
function historyFor(key) {
  clearHistory();
  $('key').value = key;
  load('versions','fact-history',{fact_key:key},(target,data) => {
    if (!data.versions.length) return target.append(empty('No versions found.'));
    for (const v of data.versions) {
      const entry = node('div','','entry');
      entry.append(v.superseded ? badge('Superseded') : badge('Current','good'),
        node('div','valid_from '+when(v.valid_from),'hint'),node('div','tx_time '+when(v.tx_time),'hint'),
        hit(v.memory_id,v.safe_text));
      target.append(entry);
    }
    $('forget').hidden = false;
    $('forget').onclick = () => mutate('forget-fact',{fact_key:key},
      'Permanently erase every version of “'+key+'” for agent '+agent()+'? This cannot be undone.');
  });
}
function diff(id) {
  showDetail('Branch diff · '+id,'branch-diff',{branch_id:id},(target,data) => {
    fields(target,{diff_digest:data.diff_digest});
    if (!data.entries.length) target.append(empty('No pending changes.'));
    for (const entry of data.entries) {
      target.append(node('p',entry.text_preview,'copy'),badge(entry.kind));
      if (entry.fact_key) target.append(factLink(entry.fact_key));
    }
  });
}
function branches(target,data) {
  if (!data.branches.length) target.append(empty('No active branches. A branch lives only in the process that forked it.'));
  for (const b of data.branches) {
    const entry = node('div','','entry');
    const info = node('div','','row');
    const tainted = b.tainted || b.kind === 'tainted';
    info.append(node('b',b.name),badge(tainted ? 'Tainted' : b.kind,tainted ? 'warn' : ''),
      node('span','#'+b.branch_id+' · '+b.delta_count+' pending','hint'));
    const actions = node('div','','actions');
    actions.append(button('Diff',() => diff(b.branch_id)));
    for (const action of ['Merge','Discard']) {
      const el = button(action,() => mutate('branch/'+action.toLowerCase(),
        {branch_id:b.branch_id},action+' branch “'+b.name+'” (#'+b.branch_id+')?'),
        action === 'Discard' ? 'danger' : '');
      if (tainted && action === 'Merge') {
        el.disabled = true;
        el.title = 'Quarantined. A tainted branch cannot merge.';
      }
      actions.append(el);
    }
    entry.append(info,actions);
    target.append(entry);
  }
}
let writing = false;
async function mutate(path,params,prompt) {
  if (writing || !confirm(prompt)) return;
  writing = true;
  try {
    const result = await api(path,params,true);
    if (result.deleted) $('key').value = '';
    refresh();
    notice(result.deleted ? 'Erased '+result.deleted.length+' versions.' :
      result.discarded ? 'Branch discarded.' : 'Merged '+result.keys_applied+' changes.');
  } catch (error) {
    notice(error.message,true);
  } finally {
    writing = false;
  }
}
async function refresh() {
  const id = agent();
  notice('');
  clearHistory();
  if ($('key').value) historyFor($('key').value);
  search();
  load('branches','branches',{},branches);
  $('live').textContent = $('active').textContent = '—';
  try {
    const data = await api('stats');
    if (agent() !== id) return;
    $('path').textContent = data.store_dir;
    $('live').textContent = data.live_memories;
    $('active').textContent = data.active_branches;
    $('guard').textContent = 'Secret guard · '+data.secret_guard;
    $('guard').className = 'tag '+(data.secret_guard === 'off' ? 'warn' : 'good');
  } catch (error) {
    notice(error.message,true);
  }
}
$('close').onclick = () => $('drawer').close();
$('drawer').onclose = () => {
  requests.delete('detail');
  $('detail').replaceChildren();
};
$('refresh').onclick = refresh;
$('agent').oninput = () => {
  $('key').value = '';
  clearHistory();
  $('branches').replaceChildren();
  requests.delete('branches');
  if ($('agent').checkValidity()) refresh();
};
$('lookup').onsubmit = event => { event.preventDefault(); historyFor($('key').value); };
$('key').oninput = clearHistory;
for (const id of ['q','valid','tx']) {
  $(id).oninput = () => {
    clearTimeout(timer);
    requests.delete('results');
    timer = setTimeout(search,180);
  };
}
$('changes').onchange = () => {
  $('valid').disabled = $('tx').disabled = $('changes').checked;
  search();
};
$('now').onclick = () => {
  $('valid').value = $('tx').value = '';
  $('changes').checked = false;
  $('changes').onchange();
};
refresh();
</script>
</body>
</html>
"""


def _inline_hash(tag):
    text = _PAGE.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


# Only the script and the style above run. An injected one would not, wherever it came from.
_CSP = (
    f"default-src 'none'; script-src {_inline_hash('script')}; style-src {_inline_hash('style')}; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)

# kiban-omega

Long-term memory for AI agents, on your own machine. An MCP server and Python bindings for [kiban-omega](https://github.com/aetosdios27/kiban-omega), an embedded database in Rust. No database server, no cloud.

To give Claude Code a memory:

```console
$ claude mcp add memory --scope user -- uvx kiban-omega
```

Any other MCP client works too: the command is `uvx kiban-omega`, or `kiban-omega` after `pip install kiban-omega` (prebuilt wheels on PyPI include the compiled library, so no Rust toolchain is needed). The agent gets tools to remember, search, list and forget, and any number of sessions can share a store — embedding requests to Ollama do not hold the store lock across sessions. Memories are kept in `~/.kiban-memory`, or wherever `KIBAN_OMEGA_DIR` says.

Like this, search goes by words and by the people and things the agent names. To search by meaning as well, install [Ollama](https://ollama.com), run `ollama pull nomic-embed-text`, and add `-e KIBAN_OMEGA_EMBED_MODEL=nomic-embed-text` before the `--`. The server asks Ollama to keep the embedding model loaded for `1h` by default (`KIBAN_OMEGA_OLLAMA_KEEP_ALIVE` changes this, or `0` to use Ollama's own setting) so idle searches stay warm. Everything still stays on your machine.

## What the server keeps next to the memories

All of these files are in the store's directory, and only your user can read them.

* `marker.key`. A secret that a memory would have contained is replaced by a marker such as `[REDACTED:kbn:env:01234567]`. The digits are made with this key, so the same password has another marker in another store. Somebody with this file can still test guesses against a marker.
* `signing.key`. The server signs the provenance of a memory that has a `trust` or a `source`. The `why` tool says `verified` only for such a signature. It covers the text, the trust tier and the source. It does not cover the scope, the fact key, the times or the entities. Another program of your user can read the key and sign too. If you lose the key, older signatures can no longer be checked.
* `activity.log`. One line of JSON for each write, redaction, fork, merge and discard, with the name that the client gave itself. It has no text of a memory, and nothing made from a secret. It has the names of branches, except those with a secret in them. The file and two older ones take 3 MiB at most.
* `inspect.sock`. A socket for programs that show what is in the store while agents use it. They can only read. [`inspection.py`](https://github.com/aetosdios27/kiban-omega/blob/master/bindings/python/kiban_omega_mcp/inspection.py) lists the requests.

With an embedding model, the server removes secrets from a text before it sends the text to Ollama. The secret guard knows common key formats, passwords in URLs, private keys, and assignments to uppercase names such as `DB_PASSWORD=...`. It does not find a password in a plain sentence.

An agent can store a memory as `untrusted_external`, `tainted_session` or `verified_agent`. The server refuses `human_signed`, as a tool call does not show that a person agreed.

Runs on Linux (x86-64 and ARM) and macOS. On Windows, use WSL.

What it does, how it compares and what it cannot do yet: [the main README](https://github.com/aetosdios27/kiban-omega#agent-memory).

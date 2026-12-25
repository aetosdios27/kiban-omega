# kiban-omega

Long-term memory for AI agents, on your own machine. An MCP server and Python bindings for [kiban-omega](https://github.com/aetosdios27/kiban-omega), an embedded database in Rust. No database server, no cloud.

To give Claude Code a memory:

```console
$ claude mcp add memory --scope user -- uvx kiban-omega
```

Any other MCP client works too: the command is `uvx kiban-omega`, or `kiban-omega` after `pip install kiban-omega` (prebuilt wheels on PyPI include the compiled library, so no Rust toolchain is needed). The agent gets tools to remember, search, list and forget, and any number of sessions can share a store — embedding requests to Ollama do not hold the store lock across sessions. Memories are kept in `~/.kiban-memory`, or wherever `KIBAN_OMEGA_DIR` says.

Like this, search goes by words and by the people and things the agent names. To search by meaning as well, install [Ollama](https://ollama.com), run `ollama pull nomic-embed-text`, and add `-e KIBAN_OMEGA_EMBED_MODEL=nomic-embed-text` before the `--`. The server asks Ollama to keep the embedding model loaded for `1h` by default (`KIBAN_OMEGA_OLLAMA_KEEP_ALIVE` changes this, or `0` to use Ollama's own setting) so idle searches stay warm. Everything still stays on your machine.

Runs on Linux (x86-64 and ARM) and macOS. On Windows, use WSL.

What it does, how it compares and what it cannot do yet: [the main README](https://github.com/aetosdios27/kiban-omega#agent-memory).

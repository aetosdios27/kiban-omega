# "Everyone on the Block" Agent-Memory Showdown (`tools/block_showdown`)

Reproducible local benchmark racing **KibanOmega** (Python `ctypes` + MCP) against real locally-runnable agent-memory competitors on the same NVMe filesystem, same corpus, and identical cached 768-dim `nomic-embed-text` vectors:

- **`KibanOmega`** (Python `ctypes` Light-Cone `HotRawColdRans` + `kiban_omega_mcp`)
- **`ChromaDB 1.5.9`** (`PersistentClient`)
- **`Qdrant Local 1.20`** (the default local vector backend underneath Mem0 OSS)
- **`Mem0 OSS 2.2.1`** (local Ollama `qwen2.5:3b` + `nomic-embed-text` + Qdrant)
- **`SQLite WAL`** (tuned `NORMAL`, `mmap_size=256 MiB`, composite indexes) & **`LMDB 3.0`** (`NO_SYNC`)
- **Hosted cloud probes** (`Supermemory`, `HydraDB`, `Zep Cloud`) — skipped honestly when API keys are unset (zero fabricated numbers).

## Reproduce

```bash
cargo build --release -p kiban-omega-ffi
uv venv tools/block_showdown/.venv
uv pip install --python tools/block_showdown/.venv/bin/python chromadb lmdb mem0ai
tools/block_showdown/.venv/bin/python tools/block_showdown/run_showdown.py
```

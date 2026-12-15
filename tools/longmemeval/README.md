# Kiban-Ω `LongMemEval_S` + `Qwen3-4B` Battleground (`tools/longmemeval`)

Reproducible head-to-head cognitive memory evaluation comparing:
1. **`kiban-omega` Cognitive Engine** (`TurboQuant 2b+QJL` + `Seismic` + `HippoRAG-2 PPR` + `Tropical Decay` + `fact_key` superseding + calibrated abstention + Light-Cone WAL + `GF(2^8)` parity)
2. **Exact `f32` Brute-Force + SQLite WAL** (exact vector cosine ceiling)
3. **Multi-Layer HNSW + SQLite WAL** (standard vector-DB architecture)

## 1. Run Deterministic 5-Category Retrieval Battleground (Offline, Zero External Setup)

```bash
cargo run --release --manifest-path tools/longmemeval/Cargo.toml
```

Evaluates all 5 `LongMemEval` categories (**Extraction**, **Multi-Session Multi-Hop**, **Temporal Reasoning**, **Knowledge Updates**, **Abstention**) on real NVMe with identical 384-dim embeddings across all three engines, reporting Recall@5, Recall@10, retrieval latency p50/p99/p999 (µs), Index RAM, Total Disk, and reopen verification.

## 2. Optional Live `Qwen3-4B` + `nomic-embed-text` Mode (Ollama)

Install Ollama and pull the pinned models:
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

Run live `Qwen3-4B` (`temperature=0, seed=42`) end-to-end QA + real `output_gate()` pre-satisfaction measurement:
```bash
cargo run --release --manifest-path tools/longmemeval/Cargo.toml -- \
  --ollama-url http://127.0.0.1:11434 --model qwen3:4b
```

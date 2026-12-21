# Kiban-Ω Cognitive Retrieval Validation

Adversarial public-API validation of Kiban-Ω's cognitive memory subsystem (`KibanOmega`, `AgentCognitiveIndex`, and lower-level public retrieval/vector modules).

All claims below are backed by executable tests in [cognitive_adversarial.rs](../tests/cognitive_adversarial.rs). Tests prefixed with `gap_` deterministically reproduce currently observed bugs or missing guarantees so the suite stays green and flags what must change once fixed.

## Reproduce

Run from the repository root:

```sh
cargo test --test cognitive_adversarial
cargo test --release --test cognitive_adversarial
```

No source files outside `tests/cognitive_adversarial.rs` and `docs/cognitive-validation.md` were modified for this validation.

## Coverage & Observed Results

| Area | Passed invariants | Documented gaps (`gap_` tests) |
| --- | --- | --- |
| Supersession & bitemporal | `fact_key` case/whitespace normalization; blank key -> `None`; distinct punctuation stays separate; out-of-order & retroactive chains across default, `as_of_valid`, `as_of_tx`, and `valid_between` survive reopen; `NaN` and `valid_from > valid_to` rejected; PPR blocks future and superseded bridges before and after reopen. | Empty/expired intervals supersede open-ended facts in default view; `valid_between` includes exclusive `valid_to` boundary; lexical time-travel filters after `cand_k`; supersession flood evicts active version from lexical `cand_k`; equal `(valid_from, tx_time, t0)` tie-break flips across reopen. |
| Namespace isolation | Distinct `agent_id`s stay isolated across `search_cognitive` (semantic, lexical, PPR), `fact_key` supersession, feedback receipts, static offsets, constraint schemas, hyperbolic search, and unknown-agent abstention. | `format_agent_prefix` wraps `agent_id % 1_000_000`, colliding decay recovery on reopen; `put_key` accepts reserved `\x00cog:` prefix and `open_with_backend` skips `MemoryId` ownership checks, allowing cross-agent injection. |
| Persistence after reopen | Core cognitive records (1,536-dim embeddings, zero-dim embeddings, empty text, entities, decay params, `fact_key`, bitemporal coordinates) survive `compact()` (`LtHash` + CRC32C-combine verified), crash/reboot, and reopen with auto-seal. | Five in-memory-only APIs are lost on reopen: feedback receipts, static query offset, session/context metadata (`is_external`, `channel`, `kind`, `typed_entities`, `speakers`), `ConstraintSchema`, and `HyperbolicIndex`. Malformed `\x00cog:` records are silently skipped. |
| Near duplicates | Exact duplicates without `fact_key` are preserved and tie-broken by ascending `MemoryId`; `RECENTER_FIRST = 64` boundary preserves `Rec@5 >= 0.90` before and after reopen; identical cited/ignored feedback stays finite. | `f16` exact rerank collapses sub-ULP `f32` near-duplicate ordering; no diversity/MMR deduplication allows near-duplicate spam to crowd out distinct relevant hits. |
| Deletion (where supported) | `TurboQuantIndex::delete`, `HyperbolicIndex::delete`, `SeismicIndex::delete`, and `HippoRagGraph::delete_memory` all exclude tombstones, return `false` on double/unknown delete, and support re-upsert revival. `SeismicIndex::search(..., exact=true)` stays exact vs `search_exact_bm25` after deletion + `seal()`. `HippoRagGraph::delete_memory` blocks PPR bridging through deleted nodes. | `KibanOmega` and `AgentCognitiveIndex` expose **no public delete API**. Deleting `\x00cog:` via `db.wal().delete(...)` leaves the live in-memory index stale until reopen. Deleting the underlying `MemoryId` via `db.wal().delete(...)` causes `get_id(mem_id)` to return `Err(ManifoldError::InvalidMagic)` after reopen, which `open_with_backend` swallows into empty text while keeping embedding and entity-graph hits live. |

## Detailed Gap Findings

### 1. Supersession & Bitemporal

1. **Empty and already-expired intervals supersede open-ended facts in default view** (`gap_empty_and_expired_interval_supersedes_open_ended_in_default_view`)
   - `src/db.rs:975` rejects only `bt.valid_from > bt.valid_to`, accepting empty half-open intervals `[t, t)`.
   - `src/cognitive.rs:399` (`version_key`) compares `(valid_from, tx_time, slot)` and ignores `valid_to`, and `TimeTravel::default()` does not filter expired entries.
   - Impact: an interval that is never valid (`[500, 500)`) or already expired (`[600, 601)` at `now_t = 1000.0`) supersedes a live `[100, ∞)` fact and reports `superseded: false`.

2. Range search now respects exclusive validity end times and excludes empty intervals.

3. **Time-travel lexical filtering occurs after `SeismicIndex::search` truncation** (`gap_time_travel_lexical_filter_happens_after_top_cand_k`)
   - `src/cognitive.rs:1015` caps lexical candidates at `cand_k` (`max(k * 6, 32) * 4 = 128` for `k = 1`) before calling `self.visible(slot, &tt)`.
   - Impact: 150 invisible newer documents with higher BM25 scores completely drop a visible historical match from lexical results. (Semantic retrieval similarly filters after a bounded `pool = max(cand_k * 4, 256)`.)

4. **Superseded versions fill lexical `cand_k` before `supersede_penalty` applies** (`gap_supersession_flood_crowds_active_version_out_of_lexical_pool`)
   - Under default view, `superseded_under` is enforced inside `graph_visible` (`src/cognitive.rs:1034`), not inside semantic or lexical candidate generation.
   - Impact: 80 superseded versions with repeated matching terms fill the entire lexical-only `cand_k = 32` pool for `k = 5`, returning 5 superseded hits and evicting the active version.

5. **Non-deterministic tie-break across reopen for equal `(valid_from, tx_time, t0)`** (`gap_equal_tx_valid_t0_tie_break_differs_after_reopen`)
   - `src/db.rs:394` sorts recovered `CognitiveRecord`s by `(tx_time, t0)` only, after iterating ordered shards in hash order.
   - Impact: when 24 versions of one `fact_key` share identical `(valid_from, tx_time, t0)`, the winning `MemoryId` flips after reopen.

### 2. Namespace Isolation

6. New writes encode the full u32 agent ID in the existing ten-byte prefix. IDs below one million retain the decimal encoding. Larger IDs use six base64 digits. Old binaries cannot interpret those extended IDs. Old high-ID writes truncated to six decimal digits cannot reliably be distinguished from low-ID writes. A mismatched cognitive sidecar fails recovery, and legacy text without a sidecar may remain ambiguous. Keep an original backup before migration.

7. Public put_key rejects the reserved cognitive prefix. Recovery checks the sidecar key and matches the full memory ID against a live ranked record owned by the same agent. This is a consistency check, not access control over the raw WAL.


### 3. Persistence After Reopen

8. **Feedback receipts and static query offset are in-memory only** (`gap_feedback_and_static_offset_lost_on_reopen`)
   - `record_cognitive_feedback` and `set_cognitive_static_offset` are not stored in `CognitiveRecord` and revert to unwarped ranking after reopen.

9. **Context metadata and external boundary are in-memory only** (`gap_context_metadata_and_external_boundary_lost_on_reopen`)
   - `put_memory_cognitive_with_context` does not persist `channel`, `kind`, `is_external`, `typed_entities`, or `speakers`.
   - Impact: after reopen, `search_cognitive_sessions(..., allow_external = false, ...)` loses `is_external = true` and allows an external decoy with stronger BM25 to outrank internal memories.

10. **`ConstraintSchema` is in-memory only** (`gap_constraint_schema_lost_on_reopen`)
    - After reopen, `search_cognitive_with_abstention` silently downgrades from Stage-2 (`OOD-B`) verification (`verification: Some(...)`, `Abstain(Reason::UnsatisfiedConstraint)`) to Stage-1 cosine-only gating (`verification: None`, `Answer`).

11. **`HyperbolicIndex` is in-memory only** (`gap_hyperbolic_index_lost_on_reopen`)
    - `put_memory_cognitive_hyperbolic` does not persist abstraction radii or rebuild `HyperbolicIndex`; `search_cognitive_hyperbolic` returns empty after reopen.

12. Malformed cognitive sidecars now fail recovery with InvalidData.

### 4. Near Duplicates

13. **`f16` exact rerank collapses sub-ULP `f32` ordering** (`gap_near_duplicate_f16_rerank_collapses_sub_ulp_ordering`)
    - `src/cognitive.rs:71` stores rerank vectors as `f16` (10-bit mantissa).
    - Two unit vectors differing by `> 5e-5` in `f32` cosine both round to `1.0` along the dominant dimension, tying in rerank and letting `MemoryId` order pick the worse vector.

14. **No diversity deduplication / MMR** (`gap_near_duplicate_spam_crowds_out_diverse_hit_without_mmr`)
    - 10 near-duplicate memories completely occupy top-5, excluding a distinct relevant document sharing the same query term and entity.

### 5. Deletion

15. **No cognitive delete API on `KibanOmega` or `AgentCognitiveIndex`**
    - Deletion exists only on lower-level modules (`TurboQuantIndex::delete`, `HyperbolicIndex::delete`, `SeismicIndex::delete`, `HippoRagGraph::delete_memory`, `WalEngine::delete`).
    - Using `db.wal().delete(...)` directly on a `\x00cog:` key leaves the live in-memory cognitive index stale until reopen (`gap_wal_delete_of_cog_sidecar_leaves_live_index_stale_and_reopen_drops_it`).
    - Recovery now rejects orphaned cognitive sidecars with InvalidData. Raw WAL deletion is not a supported cognitive deletion API.

## Not Tested Here

- `SeismicIndex` IDF/avgdl drift after large deletion ratios (exact vs approximate equivalence was verified, not score invariance against a freshly rebuilt index).
- Semantic-only time-travel pool exhaustion (>512 invisible higher-dot-product vectors).
- Full `dm-flakey` / `log-writes` kernel crash tests for `\x00cog:` records (covered only via `SimBackend::crash_and_reboot`; see [crash-testing.md](crash-testing.md)).
- `KernelFeedbackMemory::merge` CRDT commutativity and `HyperbolicConeIndex` queries.

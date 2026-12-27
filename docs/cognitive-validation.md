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
| Supersession & bitemporal | `fact_key` case/whitespace normalization; blank key -> `None`; distinct punctuation stays separate; out-of-order & retroactive chains across default, `as_of_valid`, `as_of_tx`, and `valid_between` (with exclusive `valid_to`) survive reopen; `NaN` and `valid_from > valid_to` rejected; lexical and vector time-travel filter before `cand_k`; PPR blocks future and superseded bridges before and after reopen; tied `(valid_from, tx_time)` versions preserve insert order across reopen. | Empty/expired intervals supersede open-ended facts in default view; supersession flood evicts active version from lexical `cand_k`. |
| Namespace isolation | Distinct `agent_id`s stay isolated across `search_cognitive` (semantic, lexical, PPR), `fact_key` supersession, feedback receipts, static offsets, constraint schemas, hyperbolic search, and unknown-agent abstention; full `u32` agent IDs isolate on reopen; `put_key` rejects reserved `\x00cog:` prefix and recovery verifies sidecar ownership. | Legacy pre-migration high-ID writes truncated to six decimal digits cannot be reliably distinguished from low-ID writes without a sidecar. |
| Persistence after reopen | Core cognitive records (1,536-dim embeddings, zero-dim embeddings, empty text, entities, decay params, `fact_key`, bitemporal coordinates) survive `compact()` (`LtHash` + CRC32C-combine verified), crash/reboot, and reopen; malformed or orphan `\x00cog:` sidecars fail recovery with `InvalidData`. | Four in-memory-only APIs are lost on reopen: feedback receipts, static query offset, session/context metadata (`is_external`, `channel`, `kind`, `typed_entities`, `speakers`), and `ConstraintSchema`. |
| Near duplicates | Exact duplicates without `fact_key` are preserved and tie-broken by ascending `MemoryId`; `RECENTER_FIRST = 64` boundary preserves `Rec@5 >= 0.90` before and after reopen; identical cited/ignored feedback stays finite. | `f16` exact rerank collapses sub-ULP `f32` near-duplicate ordering; no diversity/MMR deduplication allows near-duplicate spam to crowd out distinct relevant hits. |
| Deletion (where supported) | `TurboQuantIndex::delete`, `HyperbolicIndex::delete`, `SeismicIndex::delete`, and `HippoRagGraph::delete_memory` all exclude tombstones, return `false` on double/unknown delete, and support re-upsert revival. `SeismicIndex::search` returns what a plain BM25 search over the remaining memories does. `HippoRagGraph::delete_memory` blocks PPR bridging through deleted nodes. | Raw `db.wal().delete(...)` of a `\x00cog:` key bypasses `KibanOmega::delete_memory` and leaves the live in-memory index stale until reopen. |

## Detailed Gap Findings

### 1. Supersession & Bitemporal

1. **Empty and already-expired intervals supersede open-ended facts in default view** (`gap_empty_and_expired_interval_supersedes_open_ended_in_default_view`)
   - `src/db.rs:975` rejects only `bt.valid_from > bt.valid_to`, accepting empty half-open intervals `[t, t)`.
   - `src/cognitive.rs:399` (`version_key`) compares `(valid_from, tx_time, slot)` and ignores `valid_to`, and `TimeTravel::default()` does not filter expired entries.
   - Impact: an interval that is never valid (`[500, 500)`) or already expired (`[600, 601)` at `now_t = 1000.0`) supersedes a live `[100, ∞)` fact and reports `superseded: false`.

2. Range search now respects exclusive validity end times and excludes empty intervals.

3. **Fixed: time-travel lexical filtering runs inside `SeismicIndex::search_among` before `cand_k` truncation** (`time_travel_lexical_filter_runs_before_top_cand_k`)
   - Visibility filtering now happens inside both `SeismicIndex::search_among` and `TurboQuantIndex::candidates`, so invisible newer documents cannot crowd out visible historical matches.

4. **Superseded versions fill lexical `cand_k` before `supersede_penalty` applies** (`gap_supersession_flood_crowds_active_version_out_of_lexical_pool`)
   - Under default view, `superseded_under` is enforced inside `graph_visible` (`src/cognitive.rs:1034`), not inside semantic or lexical candidate generation.
   - Impact: 80 superseded versions with repeated matching terms fill the entire lexical-only `cand_k = 32` pool for `k = 5`, returning 5 superseded hits and evicting the active version.

5. **Fixed: tie-break across reopen for equal `(valid_from, tx_time)`** (`last_insert_wins_among_tied_fact_versions_after_reopen`)
   - Recovery now replays memories in the order they were inserted. Before, tied versions of a fact came back in hash order, and any of them could win.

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

11. Closed: the hyperbolic index is there again after a reopen, with all abstraction radii (`hyperbolic_index_survives_reopen`, `tests/hyperbolic_db.rs`). Memories stored by version 0.2.0 or older have no radius on disk and stay out of it.

12. Malformed cognitive sidecars now fail recovery with InvalidData.

### 4. Near Duplicates

13. **`f16` exact rerank collapses sub-ULP `f32` ordering** (`gap_near_duplicate_f16_rerank_collapses_sub_ulp_ordering`)
    - `src/cognitive.rs:71` stores rerank vectors as `f16` (10-bit mantissa).
    - Two unit vectors differing by `> 5e-5` in `f32` cosine both round to `1.0` along the dominant dimension, tying in rerank and letting `MemoryId` order pick the worse vector.

14. **No diversity deduplication / MMR** (`gap_near_duplicate_spam_crowds_out_diverse_hit_without_mmr`)
    - 10 near-duplicate memories completely occupy top-5, excluding a distinct relevant document sharing the same query term and entity. An agent with scopes ranks near copies lower, see section 6.

### 5. Deletion

15. **`KibanOmega::delete_memory` and `purge_deleted`** (`tests/memory_delete.rs`)
    - A deleted memory is gone from `get_id`, every search including time travel and sessions, and the top and recent lists, which refill. An earlier version of the fact becomes current. This holds after a reopen from a checkpoint, from a checkpoint and log, and from the log alone, and after 900 simulated power cuts.
    - After `purge_deleted`, no file of the store contains the text, its compressed form, its entities or its embedding, for records in the log and in cold segments, with and without a codec.
    - Not covered: copies the store does not own (backups, file system snapshots, flash blocks not yet reused), and process memory. Recorded feedback may hold copies until the store is closed, and so may the deduplication cache if `enable_dedup` is on with `InlineRans`.
    - Raw WAL deletion of a `\x00cog:` key is not a supported way to delete a memory (`gap_wal_delete_of_cog_sidecar_leaves_live_index_stale_and_reopen_drops_it`).

### 6. Several projects in one agent

An agent that works on several projects can store each memory with a `scope`. A search still covers everything. Three small changes to the ranking then apply:

- **Near copies.** 35% of a memory's mean cosine similarity to its three nearest neighbours comes off its similarity to the question. The neighbours are looked for in its block of 32 in the quantized index. This also applies with one scope.
- **Names.** If a name in the question occurs in few projects (80% of the possible information about the project), the others lose 18%.
- **Words.** A project loses about 3% for every point by which its best BM25 score is below the best of all.

Stores without scopes, searches of the past and searches without an embedding rank as before.

`tools/herb/run_projects.py` puts the 24 held-out products of HERB in one store (32,984 chunks) and compares it with and without scopes. Gains are in points, with 95% intervals over products. `8k` is the share of the answer's items in the first 8,000 characters.

| questions | n | cite@10 | cite@20 | 8k |
| --- | ---: | ---: | ---: | ---: |
| one product | 648 | 5.16, +1.17 [+0.7, +1.6] | 8.07, +1.58 [+1.1, +2.2] | 46.08, +5.81 [+3.2, +8.5] |
| the same without its name | 648 | 1.62, +0.23 [+0.0, +0.4] | 2.51, +0.40 [+0.2, +0.6] | 28.11, +4.64 [+1.9, +7.7] |
| "A and B" | 300 | 3.76, +0.86 [+0.6, +1.2] | 6.12, +1.09 [+0.8, +1.5] | 20.80, +5.18 [+2.6, +7.9] |
| two questions in one | 300 | 2.10, +0.56 [+0.4, +0.8] | 3.58, +0.56 [+0.3, +0.9] | 19.27, +2.64 [+0.8, +4.7] |
| "A, B and C" | 300 | 2.11, +0.44 [+0.2, +0.7] | 3.29, +0.86 [+0.5, +1.4] | 15.16, +6.36 [+5.1, +8.0] |
| every product | 61 | 0.46, +0.07 [-0.1, +0.2] | 1.02, +0.07 [-0.0, +0.2] | 10.59, +0.98 [-1.4, +3.1] |
| A compared with the others | 300 | 1.48, +0.15 [+0.1, +0.2] | 2.33, +0.24 [+0.1, +0.4] | 6.61, +0.02 [-1.0, +1.0] |
| one product, in its own store | 648 | 7.27, +0.46 [+0.2, +0.7] | 11.88, +0.37 [+0.0, +0.7] | 53.37, +5.02 [+2.6, +7.7] |

What to keep in mind:

- The constants were chosen on the 6 development products. The held-out ones were looked at twice during this work and in earlier experiments, so the gains may be somewhat optimistic. New pairs, triples and joined questions on the same products gave similar ones.
- In random order (`--shuffle`) the gains are smaller, because near copies end up in the same block less often: +0.57, +1.25 and +5.19 for one product. Without its name, cite@10 is then no longer clearly better: +0.18 [-0.0, +0.4].
- Without embeddings, the same routing gained 5.5 points for one product (8k), but lost 0.3 [-0.7, -0.0] where A is compared with the others. So it is off there.
- 65% of the questions without a name read the same for several products. Nothing can tell from the text which one is meant.
- A question about A and one that compares A with the others name the same things. Preferring A more strongly helps the first and hurts the second, which is why the changes are this small.

## Not Tested Here

- `SeismicIndex` IDF/avgdl drift after large deletion ratios (scores were not compared with those of a freshly rebuilt index).
- Semantic-only time-travel pool exhaustion (>512 invisible higher-dot-product vectors).
- Full `dm-flakey` / `log-writes` kernel crash tests for `\x00cog:` records (covered only via `SimBackend::crash_and_reboot`; see [crash-testing.md](crash-testing.md)).
- `KernelFeedbackMemory::merge` CRDT commutativity and `HyperbolicConeIndex` queries.

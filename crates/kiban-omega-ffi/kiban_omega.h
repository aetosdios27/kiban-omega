#ifndef KIBAN_OMEGA_H
#define KIBAN_OMEGA_H

#include <stdint.h>
#include <stddef.h>

KoStatus ko_put_memory_with_provenance(
    KoDb *db,
    uint32_t agent_id,
    const char *scope,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    double valid_from,
    double valid_to,
    double tx_time,
    uint8_t trust_tier,
    uint64_t branch_id,
    const char *source_utf8,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token,
    uint8_t *out_commitment_32
);

KoStatus ko_blame_memory_json(
    KoDb *db,
    uint32_t agent_id,
    KoMemoryId id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_fork_memory_branch(
    KoDb *db,
    uint32_t agent_id,
    const char *name_utf8,
    uint64_t *out_branch_id
);

KoStatus ko_put_memory_on_branch(
    KoDb *db,
    uint64_t branch_id,
    const char *scope,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    double valid_from,
    double valid_to,
    double tx_time,
    uint8_t trust_tier,
    const char *source_utf8,
    KoMemoryId *out_id,
    uint8_t *out_commitment_32
);

KoStatus ko_search_memory_branch_into(
    KoDb *db,
    uint64_t branch_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    KoCognitiveHit *out_buf,
    size_t cap,
    size_t *out_len
);

KoStatus ko_diff_memory_branch_json(
    KoDb *db,
    uint64_t branch_id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_merge_memory_branch_json(
    KoDb *db,
    uint64_t branch_id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_discard_memory_branch(
    KoDb *db,
    uint64_t branch_id
);

KoStatus ko_list_memory_branches_json(
    KoDb *db,
    uint32_t agent_id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_forget_fact_json(
    KoDb *db,
    uint32_t agent_id,
    const char *fact_key_utf8,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_fact_history_json(
    KoDb *db,
    uint32_t agent_id,
    const char *fact_key_utf8,
    uint8_t **out_ptr,
    size_t *out_len
);

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KoDb KoDb;

typedef enum KoStatus {
    KO_OK = 0,
    KO_NOT_FOUND = 1,
    KO_ERR_INVALID_ARG = -1,
    KO_ERR_IO = -2,
    KO_ERR_CORRUPT = -3,
    KO_ERR_DENIED = -4,
    KO_ERR_PANIC = -99,
} KoStatus;

typedef struct KoMemoryId {
    uint64_t lo;
    uint64_t hi;
} KoMemoryId;

typedef struct KoDurabilityToken {
    uint16_t lane_id;
    uint64_t lsn;
} KoDurabilityToken;

typedef struct KoTopEntry {
    uint64_t rank_or_score;
    uint64_t stamp;
    uint64_t locator;
} KoTopEntry;

/* All but frames_healed_on_open describe the deduplication cache. It is off, so they are 0. */
typedef struct KoStats {
    uint64_t logical_writes;
    uint64_t logical_bytes;
    uint64_t device_bytes;
    uint64_t exact_dedup_hits;
    uint64_t near_dup_hits;
    uint64_t frames_healed_on_open;
    double write_amplification;
} KoStats;

KoStatus ko_open(const char *dir_utf8, uint32_t num_lanes, int enable_parity, KoDb **out_db);

/* Like ko_open, with any of these flags. KO_OPEN_LOW_MEMORY keeps values and embeddings in an
 * unnamed file next to the store instead of in RAM: searches find the same, the store takes more
 * than twice the disk while it is open, and opening it takes longer. */
#define KO_OPEN_PARITY 1u
#define KO_OPEN_LOW_MEMORY 2u
#define KO_SECRET_GUARD_OFF 0u
#define KO_SECRET_GUARD_REDACT 1u
#define KO_SECRET_GUARD_REJECT 2u
KoStatus ko_open_flags(const char *dir_utf8, uint32_t num_lanes, uint32_t flags, KoDb **out_db);
KoStatus ko_open_secure(
    const char *dir_utf8,
    uint32_t num_lanes,
    uint32_t flags,
    uint32_t secret_guard_mode,
    const char *signer_id_utf8,
    const uint8_t *signing_key_32,
    KoDb **out_db
);
void ko_close(KoDb *db);

KoStatus ko_put_new(
    KoDb *db,
    uint32_t agent_id,
    double importance_s0,
    double ts_secs,
    const uint8_t *val_ptr,
    size_t val_len,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token
);

KoStatus ko_put_key(
    KoDb *db,
    uint16_t lane_id,
    const uint8_t *key_ptr,
    size_t key_len,
    const uint8_t *val_ptr,
    size_t val_len,
    KoDurabilityToken *out_token
);

KoStatus ko_get_id(
    KoDb *db,
    KoMemoryId id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_get_key(
    KoDb *db,
    const uint8_t *key_ptr,
    size_t key_len,
    uint8_t **out_ptr,
    size_t *out_len
);

void ko_free_buf(uint8_t *ptr, size_t len);

KoStatus ko_top_important(
    KoDb *db,
    uint32_t agent_id,
    size_t k,
    KoTopEntry **out_entries,
    size_t *out_len
);

KoStatus ko_recent_for_agent(
    KoDb *db,
    uint32_t agent_id,
    size_t k,
    KoTopEntry **out_entries,
    size_t *out_len
);

KoStatus ko_top_important_into(
    KoDb *db,
    uint32_t agent_id,
    size_t k,
    KoTopEntry *out_buf,
    size_t cap,
    size_t *out_len
);

KoStatus ko_recent_for_agent_into(
    KoDb *db,
    uint32_t agent_id,
    size_t k,
    KoTopEntry *out_buf,
    size_t cap,
    size_t *out_len
);

void ko_free_entries(KoTopEntry *ptr, size_t len);

KoStatus ko_output_gate(
    KoDb *db,
    const uint64_t *lane_lsns,
    size_t num_lanes,
    int *out_was_already_durable
);

/* Waits until the write behind token, and every earlier one of its lane, survives:
 * KO_DURABILITY_NORMAL: a crash of this process, even SIGKILL. A power failure can take the last
 *   few milliseconds of writes, never earlier ones. Does not wait for the disk.
 * KO_DURABILITY_FULL: a power failure as well. The same as ko_output_gate for one token.
 * These are the guarantees of SQLite's synchronous=NORMAL and FULL in WAL mode. */
#define KO_DURABILITY_NORMAL 1
#define KO_DURABILITY_FULL 2
KoStatus ko_commit(KoDb *db, KoDurabilityToken token, int durability);

KoStatus ko_sync_all(KoDb *db);
KoStatus ko_compact(KoDb *db, int *out_proof_ok);

/* Deletes a memory of agent_id from reads and search. KO_NOT_FOUND if the agent has none with
 * this id. Call ko_purge_deleted to also take the text off the disk. */
KoStatus ko_delete_memory(KoDb *db, uint32_t agent_id, KoMemoryId id, KoDurabilityToken *out_token);
/* Removes the text of all memories deleted so far from the store's files. */
KoStatus ko_purge_deleted(KoDb *db);
/* The id of the memory a KoTopEntry points to. KO_NOT_FOUND if it has been deleted since. */
KoStatus ko_memory_id_at(KoDb *db, uint64_t locator, KoMemoryId *out_id);

/* Replaces the embeddings of n memories of agent_id: embs holds n * dim numbers. With dim 0 it
 * takes them away. Durable on return. Ids the agent has no memory for are skipped; out_changed
 * gets the number of the others. */
KoStatus ko_set_embeddings(
    KoDb *db,
    uint32_t agent_id,
    const KoMemoryId *ids,
    size_t n,
    const float *embs,
    size_t dim,
    size_t *out_changed
);

typedef struct KoEmbeddingDim {
    KoMemoryId memory_id;
    uint32_t agent_id;
    uint32_t dim; /* 0 if the memory has no embedding. */
} KoEmbeddingDim;

/* Lists every memory that search knows, oldest first for each agent, with the length of the
 * embedding it is searched by. Free with ko_free_embedding_dims. */
KoStatus ko_embedding_dims(KoDb *db, KoEmbeddingDim **out, size_t *out_len);
void ko_free_embedding_dims(KoEmbeddingDim *ptr, size_t len);
/* Whether a newer memory with the same fact key has replaced this one. */
KoStatus ko_is_superseded(KoDb *db, uint32_t agent_id, KoMemoryId id, int *out);

KoStatus ko_on_llm_wait_hint(KoDb *db, uint32_t agent_id);
KoStatus ko_stats(KoDb *db, KoStats *out_stats);

typedef struct {
    KoMemoryId memory_id;
    float score;
    float semantic_score;
    float lexical_score;
    float graph_score;
    float temporal_score;
    int superseded;
} KoCognitiveHit;

KoStatus ko_put_memory_cognitive(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token
);

/* Batch variant of ko_put_memory_cognitive taking packed UTF-8 slices with (count + 1) offset
 * arrays and a single contiguous count * emb_dim float buffer. Each offsets array starts
 * at zero and ends at the byte length of its UTF-8 buffer. Inputs must remain unchanged
 * during the call. Supply non-overlapping output arrays of count entries. Writes run in
 * order and are not atomic. On error earlier writes may persist, and callers must not
 * consume the output arrays or blindly retry the batch. */
KoStatus ko_put_memories_cognitive_batch(
    KoDb *db,
    uint32_t agent_id,
    size_t count,
    const uint8_t *texts_buf,
    const size_t *text_offsets,
    const float *embs_buf,
    size_t emb_dim,
    const uint8_t *entities_buf,
    const size_t *entity_offsets,
    const double *lambdas,
    double default_lambda,
    const double *importances,
    double default_importance,
    const double *ts_secs,
    double default_ts_secs,
    const uint8_t *fact_keys_buf,
    const size_t *fact_key_offsets,
    KoMemoryId *out_ids,
    KoDurabilityToken *out_tokens
);

KoStatus ko_search_cognitive(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    float abstention_threshold,
    KoCognitiveHit **out_hits,
    size_t *out_len
);

/* Caller-buffer variant of ko_search_cognitive (zero FFI heap allocation, no free call). */
KoStatus ko_search_cognitive_into(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    float abstention_threshold,
    KoCognitiveHit *out_buf,
    size_t cap,
    size_t *out_len
);

/* Bitemporal write: the fact holds in the world during [valid_from, valid_to) (valid_to may be
 * +INFINITY) and was learned at tx_time. Writes sharing fact_key form a version chain. */
KoStatus ko_put_memory_bitemporal(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    double valid_from,
    double valid_to,
    double tx_time,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token
);

/* ko_put_memory_bitemporal for an agent that works on several projects. scope names the one this
 * memory belongs to, NULL or "" for none. Searches still cover everything. Once an agent has
 * scopes, those with an embedding rank near copies lower and prefer the projects that a question
 * is about. */
KoStatus ko_put_memory_scoped(
    KoDb *db,
    uint32_t agent_id,
    const char *scope,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    double valid_from,
    double valid_to,
    double tx_time,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token
);

/* Weighted, bitemporal search. Negative weight = engine default. NaN time = no filter:
 * as_of_valid ("true at"), as_of_tx ("as known at"), [valid_between_lo, valid_between_hi]. */
KoStatus ko_search_cognitive_tt(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    float abstention_threshold,
    float w_semantic,
    float w_lexical,
    float w_graph,
    float w_temporal,
    double as_of_valid,
    double as_of_tx,
    double valid_between_lo,
    double valid_between_hi,
    KoCognitiveHit **out_hits,
    size_t *out_len
);

/* Caller-buffer variant of ko_search_cognitive_tt (zero FFI heap allocation, no free call). */
KoStatus ko_search_cognitive_tt_into(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    float abstention_threshold,
    float w_semantic,
    float w_lexical,
    float w_graph,
    float w_temporal,
    double as_of_valid,
    double as_of_tx,
    double valid_between_lo,
    double valid_between_hi,
    KoCognitiveHit *out_buf,
    size_t cap,
    size_t *out_len
);

/* One change of a fact: the version that was replaced, and the next one. */
typedef struct KoCognitiveChange {
    KoMemoryId before;
    KoMemoryId after;
    double changed_at; /* valid_from of the new version */
    float drift; /* distance of their unit embeddings; NaN if one has none */
    float score;
} KoCognitiveChange;

/* Changes of facts that match a query, the best first. NaN leaves an end of between open. */
KoStatus ko_search_cognitive_changes_into(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    double between_lo,
    double between_hi,
    KoCognitiveChange *out_buf,
    size_t cap,
    size_t *out_len
);

void ko_free_cognitive_hits(KoCognitiveHit *ptr, size_t len);

typedef struct KoHyperbolicHit {
    KoMemoryId memory_id;
    float distance;
    float score;
    float radius;
} KoHyperbolicHit;

int ko_record_cognitive_feedback(
    KoDb *db,
    uint32_t agent_id,
    uint64_t receipt_id,
    const float *query_ptr,
    size_t query_len,
    const KoMemoryId *cited_ptr,
    size_t cited_len,
    const KoMemoryId *ignored_ptr,
    size_t ignored_len
);

KoStatus ko_set_cognitive_static_offset(
    KoDb *db,
    uint32_t agent_id,
    const float *offset_ptr,
    size_t offset_len
);

KoStatus ko_put_memory_cognitive_with_context(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    const char *channel,
    const char *kind,
    int is_external,
    const char *typed_entities_lines,
    const char *speakers_csv,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token
);

KoStatus ko_search_cognitive_sessions(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    float abstention_threshold,
    size_t prefix_k,
    size_t pool_size,
    const char *target_entity_type,
    int allow_external,
    double gap_secs,
    KoCognitiveHit **out_hits,
    size_t *out_len
);

KoStatus ko_set_cognitive_constraint_schema(
    KoDb *db,
    uint32_t agent_id,
    const char *predicates_lines,
    const char *roles_lines,
    const char *excluded_kinds_csv,
    int use_default_stopwords
);

KoStatus ko_search_cognitive_with_abstention(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    float abstention_threshold,
    float cosine_threshold,
    int *out_decision,
    float *out_max_cosine,
    KoCognitiveHit **out_hits,
    size_t *out_len
);

void ko_free_hyperbolic_hits(
    KoHyperbolicHit *ptr,
    size_t len
);

/* Negative or NaN abstraction_radius: the length of the vector. Radii up to 16
 * are kept apart, larger ones count as 16. They are stored with the memory. */
KoStatus ko_put_memory_cognitive_hyperbolic(
    KoDb *db,
    uint32_t agent_id,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    float abstraction_radius,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token
);

/* Negative or NaN radii are unset. At least 128 and 4 * k candidates are compared
 * closely, whatever rerank_candidates says. */
KoStatus ko_search_cognitive_hyperbolic(
    KoDb *db,
    uint32_t agent_id,
    const float *query_ptr,
    size_t query_len,
    float query_radius,
    float min_radius,
    float max_radius,
    size_t k,
    size_t rerank_candidates,
    KoHyperbolicHit **out_hits,
    size_t *out_len
);

KoStatus ko_put_memory_with_provenance(
    KoDb *db,
    uint32_t agent_id,
    const char *scope,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    double valid_from,
    double valid_to,
    double tx_time,
    uint8_t trust_tier,
    uint64_t branch_id,
    const char *source_utf8,
    KoMemoryId *out_id,
    KoDurabilityToken *out_token,
    uint8_t *out_commitment_32
);

KoStatus ko_blame_memory_json(
    KoDb *db,
    uint32_t agent_id,
    KoMemoryId id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_fork_memory_branch(
    KoDb *db,
    uint32_t agent_id,
    const char *name_utf8,
    uint64_t *out_branch_id
);

KoStatus ko_put_memory_on_branch(
    KoDb *db,
    uint64_t branch_id,
    const char *scope,
    const uint8_t *text_ptr,
    size_t text_len,
    const float *emb_ptr,
    size_t emb_len,
    const char *entities_csv,
    double lambda,
    double s0,
    double t0,
    const char *fact_key,
    double valid_from,
    double valid_to,
    double tx_time,
    uint8_t trust_tier,
    const char *source_utf8,
    KoMemoryId *out_id,
    uint8_t *out_commitment_32
);

KoStatus ko_search_memory_branch_into(
    KoDb *db,
    uint64_t branch_id,
    const uint8_t *query_ptr,
    size_t query_len,
    const float *emb_ptr,
    size_t emb_len,
    double now_t,
    size_t k,
    KoCognitiveHit *out_buf,
    size_t cap,
    size_t *out_len
);

KoStatus ko_diff_memory_branch_json(
    KoDb *db,
    uint64_t branch_id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_merge_memory_branch_json(
    KoDb *db,
    uint64_t branch_id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_discard_memory_branch(
    KoDb *db,
    uint64_t branch_id
);

KoStatus ko_list_memory_branches_json(
    KoDb *db,
    uint32_t agent_id,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_forget_fact_json(
    KoDb *db,
    uint32_t agent_id,
    const char *fact_key_utf8,
    uint8_t **out_ptr,
    size_t *out_len
);

KoStatus ko_fact_history_json(
    KoDb *db,
    uint32_t agent_id,
    const char *fact_key_utf8,
    uint8_t **out_ptr,
    size_t *out_len
);

#ifdef __cplusplus
}
#endif

#endif /* KIBAN_OMEGA_H */

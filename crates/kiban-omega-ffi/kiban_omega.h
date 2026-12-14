#ifndef KIBAN_OMEGA_H
#define KIBAN_OMEGA_H

#include <stdint.h>
#include <stddef.h>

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

void ko_free_entries(KoTopEntry *ptr, size_t len);

KoStatus ko_output_gate(
    KoDb *db,
    const uint64_t *lane_lsns,
    size_t num_lanes,
    int *out_was_already_durable
);

KoStatus ko_sync_all(KoDb *db);
KoStatus ko_compact(KoDb *db, int *out_proof_ok);
KoStatus ko_on_llm_wait_hint(KoDb *db, uint32_t agent_id);
KoStatus ko_stats(KoDb *db, KoStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* KIBAN_OMEGA_H */

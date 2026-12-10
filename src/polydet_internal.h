#ifndef POLYDET_INTERNAL_H
#define POLYDET_INTERNAL_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../include/polydet.h"

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Public ABI struct layout checks */
_Static_assert(sizeof(pd_event_t) == 128, "pd_event_t must be 128 bytes");
_Static_assert(sizeof(pd_buf_desc_t) == 112, "pd_buf_desc_t must be 112 bytes");
_Static_assert(sizeof(pd_arena_stats_t) == 80, "pd_arena_stats_t must be 80 bytes");
_Static_assert(sizeof(pd_verify_report_t) == 168, "pd_verify_report_t must be 168 bytes");

#define PD_HEAP_ALIGN        64ULL
#define PD_MIN_HEAP_BYTES    4096ULL
#define PD_BLOCK_MAGIC       0x5044424Cu /* "PDBL" */
#define PD_BLOCK_FLAG_FREE   1ULL
#define PD_ARENA_NAME_MAX    256

#define PD_ALIGN_UP(val, align) \
    (((uint64_t)(val) + ((uint64_t)(align) - 1ULL)) & ~((uint64_t)(align) - 1ULL))

#define PD_ALIGN_DOWN(val, align) \
    ((uint64_t)(val) & ~((uint64_t)(align) - 1ULL))

typedef struct pd_actor_entry {
    uint32_t actor_id;
    uint32_t runtime;
    uint32_t active;
    uint32_t reserved;
} pd_actor_entry_t;

_Static_assert(sizeof(pd_actor_entry_t) == 16, "pd_actor_entry_t must be 16 bytes");

/*
 * 64-byte coalescing boundary-tag heap block header.
 * Every block in [0, data_capacity) has block_size % 64 == 0 and >= 128.
 * Storing prev_size in every block header gives O(1) bidirectional coalescing
 * without requiring a trailing footer inside free payloads.
 */
typedef struct pd_heap_block {
    uint32_t magic;
    uint32_t flags;        /* bit 0: PD_BLOCK_FLAG_FREE */
    uint64_t block_size;   /* total bytes including 64-byte header */
    uint64_t prev_size;    /* size of preceding physical block (0 if first) */
    uint64_t slot_id;      /* owning slot_id when allocated, UINT64_MAX when free */
    uint64_t req_size;     /* requested payload bytes when allocated, 0 when free */
    uint64_t reserved[3];  /* pad to 64 bytes */
} pd_heap_block_t;

_Static_assert(sizeof(pd_heap_block_t) == 64, "pd_heap_block_t must be 64 bytes");

typedef struct pd_arena_header {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t initialized;
    uint32_t total_slots;
    uint32_t active_slots;
    uint32_t ring_capacity;
    uint32_t actor_count;
    uint32_t reserved0;

    pthread_mutex_t lock;

    uint64_t arena_bytes;
    uint64_t slots_offset;
    uint64_t ring_offset;
    uint64_t data_offset;
    uint64_t data_capacity;
    uint64_t data_used;
    uint64_t free_bytes;

    uint64_t total_events;
    uint64_t oldest_retained_seq;
    uint64_t lamport_ts;
    uint64_t seed;
    uint64_t state_hash;

    pd_actor_entry_t actors[PD_MAX_ACTORS];
} pd_arena_header_t;

typedef struct pd_trace_file_header {
    uint32_t magic;            /* PD_TRACE_MAGIC */
    uint32_t abi_version;      /* PD_ABI_VERSION */
    uint64_t seed;
    uint64_t event_count;
    uint64_t first_seq;
    uint64_t final_state_hash;
    uint32_t header_crc32c;
    uint32_t reserved;
} pd_trace_file_header_t;

_Static_assert(sizeof(pd_trace_file_header_t) == 48, "pd_trace_file_header_t must be 48 bytes");

struct pd_arena {
    pd_arena_header_t* hdr;
    pd_buf_desc_t*     slots;
    pd_event_t*        ring;
    uint8_t*           base;
    uint64_t           mapped_bytes;
    int                fd;
    char               name[PD_ARENA_NAME_MAX];
};

/* Inline SplitMix64 mixing & deterministic state_hash step */
static inline uint64_t pd_mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t pd_hash_combine(uint64_t h, uint64_t v) {
    h ^= pd_mix64(v + 0x9E3779B97F4A7C15ULL);
    return pd_mix64(h ^ (h >> 17));
}

static inline uint64_t pd_state_hash_step(uint64_t prev_hash, const pd_event_t* ev) {
    uint64_t h = prev_hash;
    h = pd_hash_combine(h, ev->seq);
    h = pd_hash_combine(h, ev->lamport_ts);
    h = pd_hash_combine(h, ev->prev_causal_seq);
    h = pd_hash_combine(h, ev->meta[0]);
    h = pd_hash_combine(h, ev->meta[1]);
    h = pd_hash_combine(h, ((uint64_t)ev->actor_id << 32) | (uint64_t)ev->runtime);
    h = pd_hash_combine(h, ((uint64_t)ev->op << 32) | (uint64_t)ev->slot_id);
    h = pd_hash_combine(h, ((uint64_t)ev->generation << 32) | (uint64_t)ev->payload_crc32c);
    h = pd_hash_combine(h, ev->payload_bytes);
    for (size_t i = 0; i < 4; i++) {
        uint64_t word = 0;
        memcpy(&word, ev->tag + i * sizeof(uint64_t), sizeof(uint64_t));
        h = pd_hash_combine(h, word);
    }
    return h;
}

static inline uint32_t pd_next_generation(uint32_t gen) {
    uint32_t next = gen + 1u;
    return (next == 0u) ? 1u : next;
}

/* Process-shared robust mutex lock/unlock helpers */
static inline int32_t pd_lock(pd_arena_t* arena) {
    if (!arena || !arena->hdr) {
        return PD_ERR_INVALID;
    }
    int rc = pthread_mutex_lock(&arena->hdr->lock);
    if (rc == 0) {
        return PD_OK;
    }
    if (rc == EOWNERDEAD) {
        if (pthread_mutex_consistent(&arena->hdr->lock) != 0) {
            return PD_ERR_CORRUPT;
        }
        return PD_OK;
    }
    if (rc == ENOTRECOVERABLE) {
        return PD_ERR_CORRUPT;
    }
    return PD_ERR_IO;
}

static inline void pd_unlock(pd_arena_t* arena) {
    if (arena && arena->hdr) {
        (void)pthread_mutex_unlock(&arena->hdr->lock);
    }
}

/* Internal cross-file helpers */
int32_t pd_arena_validate_hdr(const pd_arena_t* arena);
int32_t pd_ring_append_locked(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint32_t op,
    uint32_t slot_id,
    uint32_t generation,
    uint64_t prev_causal_seq,
    uint32_t payload_crc32c,
    uint64_t payload_bytes,
    const char* tag,
    const uint64_t meta[2],
    uint64_t* out_seq,
    uint64_t* out_lamport_ts
);

#endif /* POLYDET_INTERNAL_H */

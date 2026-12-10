#ifndef POLYDET_H
#define POLYDET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef PD_API
#  if defined(__GNUC__) && __GNUC__ >= 4
#    define PD_API __attribute__((visibility("default")))
#  else
#    define PD_API
#  endif
#endif

#define PD_MAGIC            0x50444554u /* "PDET" */
#define PD_TRACE_MAGIC      0x50445452u /* "PDTR" */
#define PD_ABI_VERSION      1u
#define PD_MAX_DIMS         4
#define PD_TAG_LEN          32
#define PD_MAX_ACTORS       64
#define PD_MAX_SLOTS        4096
#define PD_MIN_RING_CAP     64u

typedef enum pd_status {
    PD_OK            =  0,
    PD_ERR_INVALID   = -1,
    PD_ERR_NOMEM     = -2,
    PD_ERR_NOENT     = -3,
    PD_ERR_EXISTS    = -4,
    PD_ERR_BUSY      = -5,
    PD_ERR_EMPTY     = -6,
    PD_ERR_CORRUPT   = -7,
    PD_ERR_CAUSAL    = -8,
    PD_ERR_STALE_GEN = -9,
    PD_ERR_IO        = -10,
    PD_ERR_OVERFLOW  = -11
} pd_status_t;

typedef enum pd_dtype {
    PD_DTYPE_BYTES   = 0,
    PD_DTYPE_UINT8   = 1,
    PD_DTYPE_INT32   = 2,
    PD_DTYPE_INT64   = 3,
    PD_DTYPE_FLOAT32 = 4,
    PD_DTYPE_FLOAT64 = 5
} pd_dtype_t;

typedef enum pd_runtime {
    PD_RUNTIME_C      = 1,
    PD_RUNTIME_PYTHON = 2,
    PD_RUNTIME_RUBY   = 3,
    PD_RUNTIME_GO     = 4,
    PD_RUNTIME_R      = 5
} pd_runtime_t;

typedef enum pd_op {
    PD_OP_ARENA_INIT  = 1,
    PD_OP_BUF_ALLOC   = 2,
    PD_OP_BUF_PUBLISH = 3,
    PD_OP_BUF_CONSUME = 4,
    PD_OP_BUF_RELEASE = 5,
    PD_OP_CUSTOM      = 6,
    PD_OP_CHECKPOINT  = 7
} pd_op_t;

typedef enum pd_slot_state {
    PD_SLOT_FREE      = 0,
    PD_SLOT_ALLOCATED = 1,
    PD_SLOT_PUBLISHED = 2
} pd_slot_state_t;

typedef struct pd_buf_desc {
    uint32_t slot_id;
    uint32_t generation;
    uint32_t state;
    uint32_t refcount;
    uint32_t dtype;
    uint32_t ndim;
    uint32_t owner_actor_id;
    uint32_t crc32c;
    uint64_t offset;
    uint64_t size;
    int64_t  shape[4];
    int64_t  strides[4];
} pd_buf_desc_t;

typedef struct pd_event {
    uint64_t seq;
    uint64_t lamport_ts;
    uint64_t prev_causal_seq;
    uint64_t meta[2];
    uint32_t actor_id;
    uint32_t runtime;
    uint32_t op;
    uint32_t slot_id;
    uint32_t generation;
    uint32_t payload_crc32c;
    uint64_t payload_bytes;
    char     tag[32];
    uint64_t state_hash;
    uint8_t  reserved[16];
} pd_event_t;

typedef struct pd_arena_stats {
    uint64_t arena_bytes;
    uint64_t data_capacity;
    uint64_t data_used;
    uint64_t free_bytes;
    uint32_t total_slots;
    uint32_t active_slots;
    uint32_t ring_capacity;
    uint32_t reserved;
    uint64_t total_events;
    uint64_t current_lamport_ts;
    uint64_t seed;
    uint64_t state_hash;
} pd_arena_stats_t;

typedef struct pd_verify_report {
    uint64_t event_count;
    uint64_t causal_edges_checked;
    uint64_t buffers_checked;
    uint64_t final_state_hash;
    int32_t  status;
    uint32_t first_bad_index;
    char     message[128];
} pd_verify_report_t;

typedef struct pd_arena pd_arena_t;

/* Lifecycle */
PD_API pd_arena_t* pd_arena_create(
    const char* name,
    uint64_t arena_bytes,
    uint32_t ring_capacity,
    uint64_t seed,
    int32_t* out_err
);
PD_API pd_arena_t* pd_arena_open(const char* name, int32_t* out_err);
PD_API void        pd_arena_close(pd_arena_t* arena);
PD_API int32_t     pd_arena_unlink(const char* name);
PD_API int32_t     pd_arena_register_actor(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime);
PD_API int32_t     pd_arena_stats(pd_arena_t* arena, pd_arena_stats_t* out_stats);
PD_API int32_t     pd_arena_verify_heap(pd_arena_t* arena);

/* Zero-copy buffer management */
PD_API int32_t pd_buf_alloc(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint64_t size,
    uint32_t dtype,
    uint32_t ndim,
    const int64_t* shape,
    const int64_t* strides,
    uint32_t* out_slot_id,
    uint32_t* out_generation
);
PD_API void*   pd_buf_data_ptr(
    pd_arena_t* arena,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t* out_size
);
PD_API int32_t pd_buf_info(pd_arena_t* arena, uint32_t slot_id, pd_buf_desc_t* out_desc);
PD_API int32_t pd_buf_acquire(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen);
PD_API int32_t pd_buf_release(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t prev_causal_seq,
    uint64_t* out_seq
);

/* Causal messaging & deterministic event log */
PD_API int32_t pd_publish(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t prev_causal_seq,
    const char* tag,
    const uint64_t meta[2],
    uint64_t* out_seq,
    uint64_t* out_lamport_ts
);
PD_API int32_t pd_consume_next(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint64_t* cursor_seq,
    pd_event_t* out_event
);
PD_API int32_t pd_verify_buf_crc(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen, uint32_t expected_crc);
PD_API int32_t pd_log_event(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint32_t op,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t prev_causal_seq,
    const char* tag,
    const uint64_t meta[2],
    uint64_t* out_seq,
    uint64_t* out_lamport_ts
);
PD_API uint64_t pd_event_count(pd_arena_t* arena);
PD_API int32_t  pd_read_event(pd_arena_t* arena, uint64_t seq, pd_event_t* out_event);

/* Trace export, deterministic replay, and utilities */
PD_API int32_t     pd_trace_export(pd_arena_t* arena, const char* path);
PD_API int32_t     pd_trace_verify_arena(pd_arena_t* arena, pd_verify_report_t* out_report);
PD_API int32_t     pd_trace_verify_file(const char* path, pd_verify_report_t* out_report);
PD_API int32_t     pd_trace_replay_file(
    const char* path,
    uint64_t* out_replayed_events,
    uint64_t* out_final_state_hash,
    pd_verify_report_t* out_report
);
PD_API uint32_t    pd_crc32c(const void* data, uint64_t len);
PD_API uint64_t    pd_prng_next(uint64_t* state);
PD_API const char* pd_strerror(int32_t err);

#ifdef __cplusplus
}
#endif

#endif /* POLYDET_H */

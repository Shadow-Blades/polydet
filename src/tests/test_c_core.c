#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../polydet_internal.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static char g_test_dir[64];

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

#define CHECK_OK(rc) do { \
    int32_t _rc = (rc); \
    if (_rc != PD_OK) { \
        fprintf(stderr, "FAIL [%s:%d]: %s returned %d (%s)\n", \
                __FILE__, __LINE__, #rc, _rc, pd_strerror(_rc)); \
        exit(1); \
    } \
} while (0)

static void ensure_test_dir(void) {
    if (access("/dev/shm", W_OK | X_OK) == 0) {
        snprintf(g_test_dir, sizeof(g_test_dir), "/dev/shm/polydet_c_test_XXXXXX");
    } else {
        snprintf(g_test_dir, sizeof(g_test_dir), "/tmp/polydet_c_test_XXXXXX");
    }
    CHECK(mkdtemp(g_test_dir) != NULL);
}

static void cleanup_test_dir(void) {
    if (g_test_dir[0] != '\0') {
        (void)rmdir(g_test_dir);
    }
}

static void make_arena_path(char* buf, size_t sz, const char* tag) {
    snprintf(buf, sz, "%s/test_c_core_%ld_%s.arena", g_test_dir, (long)getpid(), tag);
}

static void make_trace_path(char* buf, size_t sz, const char* tag) {
    snprintf(buf, sz, "%s/test_c_core_%ld_%s.trace", g_test_dir, (long)getpid(), tag);
}

static uint32_t ref_crc32c_bitwise(const uint8_t* data, size_t len) {
    if (len == 0u || !data) {
        return 0u;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static void test_crc_and_prng(void) {
    printf("[test] crc32c & prng...\n");
    uint32_t c = pd_crc32c("123456789", 9);
    CHECK(c == 0xE3069283u);
    CHECK(pd_crc32c("", 0) == 0u);
    CHECK(pd_crc32c(NULL, 0) == 0u);

    uint8_t sample[160];
    for (size_t i = 0; i < sizeof(sample); i++) {
        sample[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    }
    for (size_t off = 0; off < 16; off++) {
        for (size_t len = 0; len <= 130; len++) {
            CHECK(pd_crc32c(sample + off, len) == ref_crc32c_bitwise(sample + off, len));
        }
    }

    uint64_t s1 = 0x123456789ABCDEF0ULL;
    uint64_t s2 = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < 10; i++) {
        CHECK(pd_prng_next(&s1) == pd_prng_next(&s2));
    }
    CHECK(strcmp(pd_strerror(PD_OK), "ok") == 0);
    CHECK(strcmp(pd_strerror(PD_ERR_STALE_GEN), "stale buffer generation") == 0);
    CHECK(strcmp(pd_strerror(-9999), "unknown error") == 0);
}

static void test_arena_lifecycle_and_naming(void) {
    printf("[test] arena lifecycle & name resolution...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "lifecycle");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    CHECK(pd_arena_create(NULL, 2u * 1024u * 1024u, 64u, 42ULL, &err) == NULL);
    CHECK(err == PD_ERR_INVALID);

    CHECK(pd_arena_create(path, 2u * 1024u * 1024u, 32u, 42ULL, &err) == NULL);
    CHECK(err == PD_ERR_INVALID);

    CHECK(pd_arena_create(path, 2u * 1024u * 1024u, 100u, 42ULL, &err) == NULL);
    CHECK(err == PD_ERR_INVALID);

    CHECK(pd_arena_create(path, 1024u, 64u, 42ULL, &err) == NULL);
    CHECK(err == PD_ERR_NOMEM);

    pd_arena_t* a = pd_arena_create(path, 2u * 1024u * 1024u, 64u, 0xCAFEBABEULL, &err);
    CHECK(a != NULL);
    CHECK(err == PD_OK);

    /* Duplicate create must fail with PD_ERR_EXISTS */
    CHECK(pd_arena_create(path, 2u * 1024u * 1024u, 64u, 1ULL, &err) == NULL);
    CHECK(err == PD_ERR_EXISTS);

    /* Open existing arena */
    pd_arena_t* a2 = pd_arena_open(path, &err);
    CHECK(a2 != NULL);
    CHECK(err == PD_OK);

    CHECK_OK(pd_arena_register_actor(a, 1u, PD_RUNTIME_C));
    CHECK_OK(pd_arena_register_actor(a, 1u, PD_RUNTIME_C)); /* idempotent */
    CHECK(pd_arena_register_actor(a, 1u, PD_RUNTIME_PYTHON) == PD_ERR_EXISTS);
    CHECK_OK(pd_arena_register_actor(a2, 2u, PD_RUNTIME_PYTHON));

    pd_arena_stats_t st;
    CHECK_OK(pd_arena_stats(a2, &st));
    CHECK(st.arena_bytes == 2u * 1024u * 1024u);
    CHECK(st.data_used == 0ULL);
    CHECK(st.free_bytes == st.data_capacity);
    CHECK(st.total_slots == PD_MAX_SLOTS);
    CHECK(st.active_slots == 0u);
    CHECK(st.ring_capacity == 64u);
    CHECK(st.total_events == 1ULL);
    CHECK(st.current_lamport_ts == 1ULL);
    CHECK(st.seed == 0xCAFEBABEULL);

    pd_event_t ev1;
    CHECK_OK(pd_read_event(a2, 1ULL, &ev1));
    CHECK(ev1.seq == 1ULL);
    CHECK(ev1.lamport_ts == 1ULL);
    CHECK(ev1.op == PD_OP_ARENA_INIT);

    CHECK_OK(pd_arena_verify_heap(a));

    pd_arena_close(a2);
    pd_arena_close(a);
    CHECK_OK(pd_arena_unlink(path));
    CHECK(pd_arena_open(path, &err) == NULL);
    CHECK(err == PD_ERR_NOENT);

    /* Test shm: and /single_slash resolution */
    char shm1[128];
    char shm2[128];
    snprintf(shm1, sizeof(shm1), "shm:/polydet_test1_%ld", (long)getpid());
    snprintf(shm2, sizeof(shm2), "/polydet_test2_%ld", (long)getpid());
    (void)pd_arena_unlink(shm1);
    (void)pd_arena_unlink(shm2);

    pd_arena_t* s1 = pd_arena_create(shm1, 1024u * 1024u, 64u, 7ULL, &err);
    CHECK(s1 != NULL && err == PD_OK);
    pd_arena_t* s1_open = pd_arena_open(shm1, &err);
    CHECK(s1_open != NULL && err == PD_OK);
    pd_arena_close(s1_open);
    pd_arena_close(s1);
    CHECK_OK(pd_arena_unlink(shm1));

    pd_arena_t* s2 = pd_arena_create(shm2, 1024u * 1024u, 64u, 8ULL, &err);
    CHECK(s2 != NULL && err == PD_OK);
    pd_arena_close(s2);
    CHECK_OK(pd_arena_unlink(shm2));
}

static void test_heap_coalescing_and_strides(void) {
    printf("[test] heap coalescing & C-contiguous strides...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "coalesce");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 2u * 1024u * 1024u, 128u, 101ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    pd_arena_stats_t init_st;
    CHECK_OK(pd_arena_stats(arena, &init_st));

    int64_t shape[2] = { 3, 4 };
    uint32_t slot[4] = {0};
    uint32_t gen[4] = {0};
    uint64_t sizes[4] = { 96ULL, 256ULL, 512ULL, 1024ULL };

    for (int i = 0; i < 4; i++) {
        CHECK_OK(pd_buf_alloc(
            arena, 1u, PD_RUNTIME_C, sizes[i],
            (i == 0) ? PD_DTYPE_FLOAT64 : PD_DTYPE_BYTES,
            (i == 0) ? 2u : 0u,
            (i == 0) ? shape : NULL,
            NULL,
            &slot[i], &gen[i]
        ));
        uint64_t out_sz = 0;
        void* p = pd_buf_data_ptr(arena, slot[i], gen[i], &out_sz);
        CHECK(p != NULL);
        CHECK(out_sz == sizes[i]);
        CHECK(((uintptr_t)p % 64u) == 0u);
    }

    pd_buf_desc_t desc0;
    CHECK_OK(pd_buf_info(arena, slot[0], &desc0));
    CHECK(desc0.ndim == 2u);
    CHECK(desc0.shape[0] == 3 && desc0.shape[1] == 4);
    CHECK(desc0.strides[0] == 32 && desc0.strides[1] == 8);

    CHECK_OK(pd_arena_verify_heap(arena));

    /* Release in non-sequential order to exercise right, left, and 3-way coalescing */
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot[1], gen[1], 0ULL, NULL));
    CHECK_OK(pd_arena_verify_heap(arena));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot[2], gen[2], 0ULL, NULL));
    CHECK_OK(pd_arena_verify_heap(arena));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot[0], gen[0], 0ULL, NULL));
    CHECK_OK(pd_arena_verify_heap(arena));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot[3], gen[3], 0ULL, NULL));
    CHECK_OK(pd_arena_verify_heap(arena));

    pd_arena_stats_t after_st;
    CHECK_OK(pd_arena_stats(arena, &after_st));
    CHECK(after_st.data_used == 0ULL);
    CHECK(after_st.free_bytes == init_st.data_capacity);
    CHECK(after_st.active_slots == 0u);

    /* Allocate almost the entire coalesced heap as a single block */
    uint32_t big_slot = 0, big_gen = 0;
    uint64_t big_req = init_st.data_capacity - 128ULL;
    CHECK_OK(pd_buf_alloc(
        arena, 1u, PD_RUNTIME_C, big_req, PD_DTYPE_BYTES, 0u, NULL, NULL, &big_slot, &big_gen
    ));
    CHECK_OK(pd_arena_verify_heap(arena));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, big_slot, big_gen, 0ULL, NULL));
    CHECK_OK(pd_arena_verify_heap(arena));

    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

static void test_refcount_and_stale_gen_aba(void) {
    printf("[test] refcounting & stale generation ABA...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "aba");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 1024u * 1024u, 64u, 999ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    uint32_t slot = 0, gen1 = 0;
    CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 128ULL, PD_DTYPE_BYTES, 0u, NULL, NULL, &slot, &gen1));
    CHECK(gen1 == 1u);

    CHECK_OK(pd_buf_acquire(arena, slot, gen1));
    pd_buf_desc_t d;
    CHECK_OK(pd_buf_info(arena, slot, &d));
    CHECK(d.refcount == 2u);

    /* First release drops refcount 2 -> 1; slot remains valid */
    CHECK_OK(pd_buf_release(arena, 2u, PD_RUNTIME_PYTHON, slot, gen1, 0ULL, NULL));
    CHECK(pd_buf_data_ptr(arena, slot, gen1, NULL) != NULL);

    /* Second release drops refcount 1 -> 0; slot freed & generation increments */
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot, gen1, 0ULL, NULL));
    CHECK(pd_buf_data_ptr(arena, slot, gen1, NULL) == NULL);
    CHECK(pd_buf_acquire(arena, slot, gen1) == PD_ERR_STALE_GEN);
    CHECK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot, gen1, 0ULL, NULL) == PD_ERR_STALE_GEN);
    CHECK(pd_publish(arena, 1u, PD_RUNTIME_C, slot, gen1, 0ULL, "x", NULL, NULL, NULL) == PD_ERR_STALE_GEN);

    /* Reallocate same slot -> gen2 must be 2, stale gen1 still rejected */
    uint32_t slot2 = 0, gen2 = 0;
    CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 128ULL, PD_DTYPE_BYTES, 0u, NULL, NULL, &slot2, &gen2));
    CHECK(slot2 == slot);
    CHECK(gen2 == 2u);
    CHECK(pd_buf_acquire(arena, slot, gen1) == PD_ERR_STALE_GEN);
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot2, gen2, 0ULL, NULL));

    CHECK_OK(pd_arena_verify_heap(arena));
    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

static void test_multiprocess_fork_and_robust_lock(void) {
    printf("[test] multi-process fork() IPC & robust mutex...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "fork_ipc");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 2u * 1024u * 1024u, 128u, 555ULL, &err);
    CHECK(arena != NULL && err == PD_OK);
    CHECK_OK(pd_arena_register_actor(arena, 1u, PD_RUNTIME_C));

    uint32_t p_slot = 0, p_gen = 0;
    int64_t shape[1] = { 16 };
    CHECK_OK(pd_buf_alloc(
        arena, 1u, PD_RUNTIME_C, 16ULL * sizeof(int32_t), PD_DTYPE_INT32, 1u, shape, NULL, &p_slot, &p_gen
    ));

    int32_t* p_data = (int32_t*)pd_buf_data_ptr(arena, p_slot, p_gen, NULL);
    CHECK(p_data != NULL);
    for (int i = 0; i < 16; i++) {
        p_data[i] = (i + 1) * 10;
    }

    uint64_t pub_seq = 0, pub_ts = 0;
    uint64_t meta[2] = { 100ULL, 200ULL };
    CHECK_OK(pd_publish(arena, 1u, PD_RUNTIME_C, p_slot, p_gen, 0ULL, "parent_vec", meta, &pub_seq, &pub_ts));

    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        int32_t cerr = PD_OK;
        pd_arena_t* child_a = pd_arena_open(path, &cerr);
        if (!child_a || cerr != PD_OK) _exit(2);
        if (pd_arena_register_actor(child_a, 2u, PD_RUNTIME_PYTHON) != PD_OK) _exit(3);

        uint64_t cursor = 0ULL;
        pd_event_t ev;
        uint64_t parent_pub_seq = 0ULL;
        uint32_t recv_slot = 0, recv_gen = 0, recv_crc = 0;
        while (pd_consume_next(child_a, 2u, PD_RUNTIME_PYTHON, &cursor, &ev) == PD_OK) {
            if (ev.op == PD_OP_BUF_PUBLISH) {
                parent_pub_seq = ev.seq;
                recv_slot = ev.slot_id;
                recv_gen = ev.generation;
                recv_crc = ev.payload_crc32c;
            }
        }
        if (parent_pub_seq == 0ULL) _exit(4);
        if (pd_buf_acquire(child_a, recv_slot, recv_gen) != PD_OK) _exit(5);
        if (pd_verify_buf_crc(child_a, recv_slot, recv_gen, recv_crc) != PD_OK) _exit(6);

        const int32_t* vec = (const int32_t*)pd_buf_data_ptr(child_a, recv_slot, recv_gen, NULL);
        if (!vec) _exit(7);
        int64_t sum = 0;
        for (int i = 0; i < 16; i++) sum += vec[i];

        uint32_t out_slot = 0, out_gen = 0;
        if (pd_buf_alloc(child_a, 2u, PD_RUNTIME_PYTHON, sizeof(int64_t), PD_DTYPE_INT64, 0u, NULL, NULL,
                         &out_slot, &out_gen) != PD_OK) _exit(8);
        int64_t* res = (int64_t*)pd_buf_data_ptr(child_a, out_slot, out_gen, NULL);
        if (!res) _exit(9);
        *res = sum;

        uint64_t c_seq = 0, c_ts = 0;
        if (pd_publish(child_a, 2u, PD_RUNTIME_PYTHON, out_slot, out_gen, parent_pub_seq,
                       "child_sum", NULL, &c_seq, &c_ts) != PD_OK) _exit(10);
        if (pd_buf_release(child_a, 2u, PD_RUNTIME_PYTHON, recv_slot, recv_gen, c_seq, NULL) != PD_OK) _exit(11);

        pd_arena_close(child_a);
        _exit(0);
    }

    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    uint64_t cursor = pub_seq;
    pd_event_t cev;
    bool found_child = false;
    while (pd_consume_next(arena, 1u, PD_RUNTIME_C, &cursor, &cev) == PD_OK) {
        if (cev.op == PD_OP_BUF_PUBLISH && cev.actor_id == 2u) {
            found_child = true;
            CHECK(cev.prev_causal_seq == pub_seq);
            CHECK(cev.lamport_ts > pub_ts);
            CHECK_OK(pd_verify_buf_crc(arena, cev.slot_id, cev.generation, cev.payload_crc32c));
            const int64_t* sum_ptr = (const int64_t*)pd_buf_data_ptr(arena, cev.slot_id, cev.generation, NULL);
            CHECK(sum_ptr != NULL && *sum_ptr == 1360);
            CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, cev.slot_id, cev.generation, cev.seq, NULL));
        }
    }
    CHECK(found_child);
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, p_slot, p_gen, 0ULL, NULL));

    /* Test EOWNERDEAD recovery: child locks robust mutex and exits without unlocking */
    pid_t dead_owner = fork();
    CHECK(dead_owner >= 0);
    if (dead_owner == 0) {
        int32_t cerr = PD_OK;
        pd_arena_t* ca = pd_arena_open(path, &cerr);
        if (!ca || cerr != PD_OK) _exit(20);
        if (pthread_mutex_lock(&ca->hdr->lock) != 0) _exit(21);
        _exit(0); /* intentionally exit while holding process-shared robust mutex */
    }
    CHECK(waitpid(dead_owner, &status, 0) == dead_owner);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    pd_arena_stats_t stats;
    CHECK_OK(pd_arena_stats(arena, &stats));
    CHECK_OK(pd_arena_verify_heap(arena));
    pd_verify_report_t report;
    CHECK_OK(pd_trace_verify_arena(arena, &report));
    CHECK(report.causal_edges_checked >= 2ULL);

    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

static void test_crc_corruption_detection(void) {
    printf("[test] CRC32C bit-flip corruption detection...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "corrupt");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 1024u * 1024u, 64u, 1234ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    uint32_t slot = 0, gen = 0;
    CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 256ULL, PD_DTYPE_UINT8, 0u, NULL, NULL, &slot, &gen));
    uint8_t* ptr = (uint8_t*)pd_buf_data_ptr(arena, slot, gen, NULL);
    CHECK(ptr != NULL);
    for (int i = 0; i < 256; i++) ptr[i] = (uint8_t)i;

    CHECK_OK(pd_publish(arena, 1u, PD_RUNTIME_C, slot, gen, 0ULL, "payload", NULL, NULL, NULL));

    pd_buf_desc_t desc;
    CHECK_OK(pd_buf_info(arena, slot, &desc));
    CHECK_OK(pd_verify_buf_crc(arena, slot, gen, desc.crc32c));

    /* Flip 1 bit silently in shared memory */
    ptr[42] ^= 0x01u;
    CHECK(pd_verify_buf_crc(arena, slot, gen, desc.crc32c) == PD_ERR_CORRUPT);

    pd_verify_report_t report;
    CHECK(pd_trace_verify_arena(arena, &report) == PD_ERR_CORRUPT);
    CHECK(report.status == PD_ERR_CORRUPT);

    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot, gen, 0ULL, NULL));
    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

static void test_ring_wraparound_overflow(void) {
    printf("[test] ring wraparound & overflow...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "wrap");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 1024u * 1024u, PD_MIN_RING_CAP, 777ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    uint64_t last_seq = 1ULL;
    for (int i = 0; i < 90; i++) {
        uint64_t meta[2] = { (uint64_t)i, 0ULL };
        CHECK_OK(pd_log_event(
            arena, 1u, PD_RUNTIME_C, PD_OP_CUSTOM, UINT32_MAX, 0u, last_seq, "tick", meta, &last_seq, NULL
        ));
    }

    uint64_t total = pd_event_count(arena);
    CHECK(total == 91ULL);

    pd_event_t ev;
    CHECK(pd_read_event(arena, 1ULL, &ev) == PD_ERR_OVERFLOW);
    CHECK(pd_read_event(arena, total - PD_MIN_RING_CAP, &ev) == PD_ERR_OVERFLOW);
    CHECK_OK(pd_read_event(arena, total - PD_MIN_RING_CAP + 1ULL, &ev));
    CHECK(ev.seq == total - PD_MIN_RING_CAP + 1ULL);

    uint64_t stale_cursor = 0ULL;
    CHECK(pd_consume_next(arena, 2u, PD_RUNTIME_C, &stale_cursor, &ev) == PD_ERR_OVERFLOW);

    uint64_t valid_cursor = total - PD_MIN_RING_CAP;
    uint64_t read_count = 0ULL;
    while (pd_consume_next(arena, 2u, PD_RUNTIME_C, &valid_cursor, &ev) == PD_OK) {
        read_count++;
        CHECK(ev.seq == (total - PD_MIN_RING_CAP) + read_count);
    }
    CHECK(read_count == PD_MIN_RING_CAP);
    CHECK(pd_consume_next(arena, 2u, PD_RUNTIME_C, &valid_cursor, &ev) == PD_ERR_EMPTY);

    char trace_path[256];
    make_trace_path(trace_path, sizeof(trace_path), "wrap_fail");
    CHECK(pd_trace_export(arena, trace_path) == PD_ERR_OVERFLOW);

    pd_verify_report_t report;
    CHECK_OK(pd_trace_verify_arena(arena, &report));
    CHECK(report.event_count == PD_MIN_RING_CAP);

    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

static uint64_t run_deterministic_script(const char* arena_name, const char* trace_path, uint64_t seed) {
    (void)pd_arena_unlink(arena_name);
    int32_t err = PD_OK;
    pd_arena_t* a = pd_arena_create(arena_name, 1024u * 1024u, 128u, seed, &err);
    CHECK(a != NULL && err == PD_OK);

    uint32_t s = 0, g = 0;
    int64_t shape[2] = { 2, 3 };
    CHECK_OK(pd_buf_alloc(a, 1u, PD_RUNTIME_C, 24ULL, PD_DTYPE_INT32, 2u, shape, NULL, &s, &g));
    int32_t* p = (int32_t*)pd_buf_data_ptr(a, s, g, NULL);
    for (int i = 0; i < 6; i++) p[i] = i * 3 + 1;

    uint64_t seq1 = 0, seq2 = 0;
    uint64_t m[2] = { 11ULL, 22ULL };
    CHECK_OK(pd_publish(a, 1u, PD_RUNTIME_C, s, g, 1ULL, "step1", m, &seq1, NULL));
    CHECK_OK(pd_log_event(a, 2u, PD_RUNTIME_PYTHON, PD_OP_BUF_CONSUME, s, g, seq1, "ack", NULL, &seq2, NULL));
    CHECK_OK(pd_buf_release(a, 1u, PD_RUNTIME_C, s, g, seq2, NULL));

    pd_arena_stats_t st;
    CHECK_OK(pd_arena_stats(a, &st));

    pd_verify_report_t rep;
    CHECK_OK(pd_trace_verify_arena(a, &rep));
    CHECK(rep.final_state_hash == st.state_hash);

    if (trace_path) {
        CHECK_OK(pd_trace_export(a, trace_path));
    }

    pd_arena_close(a);
    CHECK_OK(pd_arena_unlink(arena_name));
    return st.state_hash;
}

static void copy_and_tamper(
    const char* src_path,
    const char* dst_path,
    size_t offset,
    uint8_t xor_mask,
    bool truncate_10
) {
    FILE* in = fopen(src_path, "rb");
    CHECK(in != NULL);
    fseek(in, 0, SEEK_END);
    long fsz = ftell(in);
    fseek(in, 0, SEEK_SET);
    CHECK(fsz > (long)sizeof(pd_trace_file_header_t));

    uint8_t* buf = malloc((size_t)fsz);
    CHECK(buf != NULL);
    CHECK(fread(buf, 1, (size_t)fsz, in) == (size_t)fsz);
    fclose(in);

    size_t out_sz = (size_t)fsz;
    if (truncate_10) {
        out_sz -= 10;
    } else {
        CHECK(offset < out_sz);
        buf[offset] ^= xor_mask;
    }

    FILE* out = fopen(dst_path, "wb");
    CHECK(out != NULL);
    CHECK(fwrite(buf, 1, out_sz, out) == out_sz);
    fclose(out);
    free(buf);
}

static void test_trace_export_replay_and_tampering(void) {
    printf("[test] deterministic replay & trace tampering detection...\n");
    char arena1[256], arena2[256], trace_ok[256], trace_bad[256];
    make_arena_path(arena1, sizeof(arena1), "det1");
    make_arena_path(arena2, sizeof(arena2), "det2");
    make_trace_path(trace_ok, sizeof(trace_ok), "good");
    make_trace_path(trace_bad, sizeof(trace_bad), "tamper");

    uint64_t h1 = run_deterministic_script(arena1, trace_ok, 0xDEADBEEF12345678ULL);
    uint64_t h2 = run_deterministic_script(arena2, NULL, 0xDEADBEEF12345678ULL);
    CHECK(h1 == h2);

    pd_verify_report_t rep;
    CHECK_OK(pd_trace_verify_file(trace_ok, &rep));
    CHECK(rep.status == PD_OK);
    CHECK(rep.event_count == 5ULL); /* INIT, ALLOC, PUBLISH, CONSUME, RELEASE */
    CHECK(rep.causal_edges_checked == 3ULL);
    CHECK(rep.final_state_hash == h1);

    uint64_t replayed_cnt = 0, replayed_hash = 0;
    CHECK_OK(pd_trace_replay_file(trace_ok, &replayed_cnt, &replayed_hash, &rep));
    CHECK(replayed_cnt == 5ULL);
    CHECK(replayed_hash == h1);

    /* 1. Tamper header magic -> PD_ERR_CORRUPT */
    copy_and_tamper(trace_ok, trace_bad, offsetof(pd_trace_file_header_t, magic), 0x01u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CORRUPT);

    /* 2. Tamper header seed -> PD_ERR_CORRUPT */
    copy_and_tamper(trace_ok, trace_bad, offsetof(pd_trace_file_header_t, seed), 0x01u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CORRUPT);

    /* 3. Tamper event[2] (PD_OP_BUF_PUBLISH) state_hash -> PD_ERR_CORRUPT */
    size_t ev2_off = sizeof(pd_trace_file_header_t) + 2u * sizeof(pd_event_t);
    copy_and_tamper(trace_ok, trace_bad, ev2_off + offsetof(pd_event_t, state_hash), 0x01u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CORRUPT);
    CHECK(rep.first_bad_index == 2u);

    /* 4. Tamper event[2] prev_causal_seq to >= seq -> PD_ERR_CAUSAL */
    copy_and_tamper(trace_ok, trace_bad, ev2_off + offsetof(pd_event_t, prev_causal_seq), 0x04u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CAUSAL);
    CHECK(rep.first_bad_index == 2u);

    /* 5. Tamper event[2] seq -> PD_ERR_CAUSAL */
    copy_and_tamper(trace_ok, trace_bad, ev2_off + offsetof(pd_event_t, seq), 0x10u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CAUSAL);

    /* 6. Tamper event[2] lamport_ts -> PD_ERR_CAUSAL */
    copy_and_tamper(trace_ok, trace_bad, ev2_off + offsetof(pd_event_t, lamport_ts), 0x02u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CAUSAL);

    /* 7. Tamper event[2] generation -> PD_ERR_STALE_GEN */
    copy_and_tamper(trace_ok, trace_bad, ev2_off + offsetof(pd_event_t, generation), 0x02u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_STALE_GEN);

    /* 8. Tamper reserved bytes -> PD_ERR_CORRUPT */
    copy_and_tamper(trace_ok, trace_bad, ev2_off + offsetof(pd_event_t, reserved), 0x42u, false);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CORRUPT);
    CHECK(rep.first_bad_index == 2u);

    /* 9. Truncated file -> PD_ERR_CORRUPT */
    copy_and_tamper(trace_ok, trace_bad, 0u, 0u, true);
    CHECK(pd_trace_verify_file(trace_bad, &rep) == PD_ERR_CORRUPT);

    (void)unlink(trace_ok);
    (void)unlink(trace_bad);
}

static void test_hardened_validation_and_atomicity(void) {
    printf("[test] hardened validation, release atomicity & EOWNERDEAD check...\n");
    char path[256];
    make_arena_path(path, sizeof(path), "hardened");
    (void)pd_arena_unlink(path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 2u * 1024u * 1024u, 64u, 888ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    /* Shape vs size mismatch, negative stride, and valid zero-stride broadcast */
    uint32_t s = 0, g = 0;
    int64_t big_shape[2] = { 1000, 1000 };
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 8ULL, PD_DTYPE_FLOAT64, 2u, big_shape, NULL, &s, &g) == PD_ERR_INVALID);
    int64_t bcast_shape[2] = { 4, 4 };
    int64_t neg_strides[2] = { -8, 8 };
    int64_t zero_strides[2] = { 0, 0 };
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 64ULL, PD_DTYPE_FLOAT64, 2u, bcast_shape, neg_strides, &s, &g) == PD_ERR_INVALID);
    CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 8ULL, PD_DTYPE_FLOAT64, 2u, bcast_shape, zero_strides, &s, &g));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, 0ULL, NULL));

    /* pd_log_event must reject forged lifecycle ops & BUF_CONSUME without generation */
    CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_ARENA_INIT, UINT32_MAX, 0u, 0ULL, "x", NULL, NULL, NULL) == PD_ERR_INVALID);
    CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_BUF_ALLOC, 0u, 0u, 0ULL, "x", NULL, NULL, NULL) == PD_ERR_INVALID);
    CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_BUF_PUBLISH, 0u, 0u, 0ULL, "x", NULL, NULL, NULL) == PD_ERR_INVALID);
    CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_BUF_RELEASE, 0u, 0u, 0ULL, "x", NULL, NULL, NULL) == PD_ERR_INVALID);
    CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_BUF_CONSUME, 0u, 0u, 0ULL, "x", NULL, NULL, NULL) == PD_ERR_INVALID);

    /* Validate header catches oversized ring_capacity and data_offset u64 wraparound */
    pd_arena_stats_t hdr_st;
    uint32_t orig_rcap = arena->hdr->ring_capacity;
    arena->hdr->ring_capacity = 1048576u;
    CHECK(pd_arena_stats(arena, &hdr_st) == PD_ERR_CORRUPT);
    arena->hdr->ring_capacity = orig_rcap;

    uint64_t orig_doff = arena->hdr->data_offset;
    arena->hdr->data_offset = UINT64_MAX - 100ULL;
    CHECK(pd_arena_stats(arena, &hdr_st) == PD_ERR_CORRUPT);
    arena->hdr->data_offset = orig_doff;
    CHECK_OK(pd_arena_stats(arena, &hdr_st));

    /* Failed pd_buf_release (corrupt causal parent) must NOT mutate refcount or corrupt heap */
    CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 64ULL, PD_DTYPE_BYTES, 0u, NULL, NULL, &s, &g));
    uint64_t target_seq = 0ULL;
    CHECK_OK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_CUSTOM, UINT32_MAX, 0u, 0ULL, "target", NULL, &target_seq, NULL));
    uint64_t tidx = (target_seq - 1ULL) & ((uint64_t)arena->hdr->ring_capacity - 1ULL);
    uint64_t saved_seq = arena->ring[tidx].seq;
    arena->ring[tidx].seq = 999999ULL;
    CHECK(pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, target_seq, NULL) == PD_ERR_CORRUPT);
    pd_buf_desc_t desc;
    CHECK_OK(pd_buf_info(arena, s, &desc));
    CHECK(desc.refcount == 1u && desc.state == PD_SLOT_ALLOCATED);
    CHECK_OK(pd_arena_verify_heap(arena));
    arena->ring[tidx].seq = saved_seq;
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, target_seq, NULL));

    /* EOWNERDEAD recovery must flag PD_ERR_CORRUPT if dying owner left heap corrupted */
    pid_t bad_owner = fork();
    CHECK(bad_owner >= 0);
    if (bad_owner == 0) {
        int32_t cerr = PD_OK;
        pd_arena_t* ca = pd_arena_open(path, &cerr);
        if (!ca || cerr != PD_OK) _exit(20);
        if (pthread_mutex_lock(&ca->hdr->lock) != 0) _exit(21);
        ca->hdr->data_used = 123456ULL; /* simulate torn heap update mid-mutation */
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(bad_owner, &status, 0) == bad_owner);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(pd_arena_verify_heap(arena) == PD_ERR_CORRUPT);
    pd_arena_stats_t st;
    CHECK(pd_arena_stats(arena, &st) == PD_ERR_CORRUPT);

    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

typedef struct thread_worker_arg {
    pd_arena_t* arena;
    uint32_t    actor_id;
    int         iters;
} thread_worker_arg_t;

static void* thread_worker_fn(void* raw) {
    thread_worker_arg_t* arg = (thread_worker_arg_t*)raw;
    for (int i = 0; i < arg->iters; i++) {
        uint32_t slot = 0, gen = 0;
        uint64_t sz = 64ULL + (uint64_t)((i % 5) * 64);
        CHECK_OK(pd_buf_alloc(
            arg->arena, arg->actor_id, PD_RUNTIME_C, sz, PD_DTYPE_UINT8, 0u, NULL, NULL, &slot, &gen
        ));
        uint8_t* ptr = (uint8_t*)pd_buf_data_ptr(arg->arena, slot, gen, NULL);
        CHECK(ptr != NULL);
        memset(ptr, (int)(arg->actor_id + (uint32_t)i), (size_t)sz);

        uint64_t pub_seq = 0, pub_ts = 0;
        CHECK_OK(pd_publish(
            arg->arena, arg->actor_id, PD_RUNTIME_C, slot, gen, 1ULL, "mt_pub", NULL, &pub_seq, &pub_ts
        ));
        CHECK(pub_seq >= 2ULL && pub_ts >= 2ULL);

        pd_buf_desc_t info;
        CHECK_OK(pd_buf_info(arg->arena, slot, &info));
        CHECK_OK(pd_verify_buf_crc(arg->arena, slot, gen, info.crc32c));
        CHECK_OK(pd_buf_release(arg->arena, arg->actor_id, PD_RUNTIME_C, slot, gen, pub_seq, NULL));
    }
    return NULL;
}

static void test_edge_cases_and_multithread_stress(void) {
    printf("[test] edge cases & multi-thread contention...\n");
    char path[256];
    char trace_path[256];
    make_arena_path(path, sizeof(path), "mt");
    make_trace_path(trace_path, sizeof(trace_path), "mt");
    (void)pd_arena_unlink(path);
    (void)unlink(trace_path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(path, 4u * 1024u * 1024u, 1024u, 2026ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    /* Negative edge cases */
    uint32_t s = 0, g = 0;
    int64_t shape[2] = { 2, 2 };
    int64_t custom_strides[2] = { 16, 4 };
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 0ULL, PD_DTYPE_BYTES, 0u, NULL, NULL, &s, &g) == PD_ERR_INVALID);
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 16ULL, PD_DTYPE_BYTES, 5u, shape, NULL, &s, &g) == PD_ERR_INVALID);
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, UINT64_MAX - 10ULL, PD_DTYPE_BYTES, 0u, NULL, NULL, &s, &g) == PD_ERR_NOMEM);
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 32ULL, PD_DTYPE_INT32, 2u, shape, custom_strides, &s, &g) == PD_OK);

    pd_buf_desc_t d;
    CHECK_OK(pd_buf_info(arena, s, &d));
    CHECK(d.strides[0] == 16 && d.strides[1] == 4);

    /* Causal parent out-of-range check */
    CHECK(pd_publish(arena, 1u, PD_RUNTIME_C, s, g, 99999ULL, "bad", NULL, NULL, NULL) == PD_ERR_CAUSAL);
    CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_CHECKPOINT, UINT32_MAX, 0u, 99999ULL, "bad", NULL, NULL, NULL) == PD_ERR_CAUSAL);
    CHECK_OK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_CHECKPOINT, UINT32_MAX, 0u, 1ULL, "ckpt", NULL, NULL, NULL));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, 0ULL, NULL));

    /* 4 pthreads concurrently allocating/publishing/verifying/releasing */
    pthread_t tids[4];
    thread_worker_arg_t args[4];
    for (int i = 0; i < 4; i++) {
        args[i].arena = arena;
        args[i].actor_id = (uint32_t)(10 + i);
        args[i].iters = 40;
        CHECK_OK(pd_arena_register_actor(arena, args[i].actor_id, PD_RUNTIME_C));
        CHECK(pthread_create(&tids[i], NULL, thread_worker_fn, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(tids[i], NULL) == 0);
    }

    CHECK_OK(pd_arena_verify_heap(arena));
    pd_arena_stats_t st;
    CHECK_OK(pd_arena_stats(arena, &st));
    CHECK(st.active_slots == 0u);
    CHECK(st.data_used == 0ULL);
    CHECK(st.free_bytes == st.data_capacity);
    CHECK(st.total_events == 4ULL + 4ULL * 40ULL * 3ULL);

    pd_verify_report_t rep;
    CHECK_OK(pd_trace_verify_arena(arena, &rep));
    CHECK(rep.event_count == st.total_events);
    CHECK_OK(pd_trace_export(arena, trace_path));

    uint64_t r_cnt = 0, r_hash = 0;
    CHECK_OK(pd_trace_replay_file(trace_path, &r_cnt, &r_hash, &rep));
    CHECK(r_cnt == st.total_events);
    CHECK(r_hash == st.state_hash);

    (void)unlink(trace_path);
    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(path));
}

int main(void) {
    ensure_test_dir();
    test_crc_and_prng();
    test_arena_lifecycle_and_naming();
    test_heap_coalescing_and_strides();
    test_refcount_and_stale_gen_aba();
    test_multiprocess_fork_and_robust_lock();
    test_crc_corruption_detection();
    test_ring_wraparound_overflow();
    test_trace_export_replay_and_tampering();
    test_edge_cases_and_multithread_stress();
    test_hardened_validation_and_atomicity();
    cleanup_test_dir();
    printf("ALL C CORE TESTS PASSED!\n");
    return 0;
}

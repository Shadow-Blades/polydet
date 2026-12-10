#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../../include/polydet_notify.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

#define CHECK_EQ_I32(actual, expected) do { \
    int32_t _a = (actual); \
    int32_t _e = (expected); \
    if (_a != _e) { \
        fprintf(stderr, "FAIL [%s:%d]: %s == %d (expected %d)\n", \
                __FILE__, __LINE__, #actual, _a, _e); \
        exit(1); \
    } \
} while (0)

static uint64_t now_ns(void) {
    struct timespec ts;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static int count_open_fds(void) {
    DIR* dir = opendir("/proc/self/fd");
    if (!dir) {
        return -1;
    }
    int dir_fd = dirfd(dir);
    int count = 0;
    struct dirent* ent = NULL;
    while ((ent = readdir(dir)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        int fd = atoi(ent->d_name);
        if (fd != dir_fd) {
            count++;
        }
    }
    closedir(dir);
    return count;
}

typedef struct delayed_wake_arg {
    pd_notifier_t* notifier;
    pd_fast_ring_t* ring;
} delayed_wake_arg_t;

static void* delayed_wake_thread(void* arg) {
    delayed_wake_arg_t* a = (delayed_wake_arg_t*)arg;
    struct timespec ts = { .tv_sec = 0, .tv_nsec = 5000000L };
    nanosleep(&ts, NULL);
    pd_fast_msg_t m = { .slot_id = 42u, .generation = 7u, .seq = 777ULL, .meta = 888ULL };
    CHECK_EQ_I32(pd_fast_ring_push(a->ring, &m), PD_OK);
    CHECK_EQ_I32(pd_notifier_wake(a->notifier, a->ring), PD_OK);
    return NULL;
}

static void* alloc_aligned_ring_mem(uint32_t capacity, uint64_t* out_bytes) {
    uint64_t bytes = pd_fast_ring_bytes(capacity);
    CHECK(bytes > 0ULL);
    size_t alloc_sz = (size_t)(((bytes + 63ULL) / 64ULL) * 64ULL);
    void* mem = aligned_alloc(64u, alloc_sz);
    CHECK(mem != NULL);
    memset(mem, 0, alloc_sz);
    *out_bytes = bytes;
    return mem;
}

static void test_validation_and_edges(void) {
    printf("[test] validation edges & notifier coalescing...\n");

    CHECK(sizeof(pd_fast_msg_t) == 24u);
    CHECK(sizeof(pd_fast_ring_t) == 256u);
    CHECK(_Alignof(pd_fast_ring_t) == 64u);
    CHECK(offsetof(pd_fast_ring_t, head) == 64u);
    CHECK(offsetof(pd_fast_ring_t, tail) == 128u);
    CHECK(offsetof(pd_fast_ring_t, wait_pending) == 192u);
    CHECK(offsetof(pd_fast_ring_t, slots) == 256u);

    /* pd_fast_ring_bytes validation */
    CHECK(pd_fast_ring_bytes(0u) == 0ULL);
    CHECK(pd_fast_ring_bytes(1u) == 0ULL);
    CHECK(pd_fast_ring_bytes(8u) == 0ULL);
    CHECK(pd_fast_ring_bytes(15u) == 0ULL);
    CHECK(pd_fast_ring_bytes(17u) == 0ULL);
    CHECK(pd_fast_ring_bytes(31u) == 0ULL);
    CHECK(pd_fast_ring_bytes(100u) == 0ULL);
    CHECK(pd_fast_ring_bytes(UINT32_MAX) == 0ULL);
    CHECK(pd_fast_ring_bytes(16u) == 256ULL + 16ULL * 24ULL);
    CHECK(pd_fast_ring_bytes(64u) == 256ULL + 64ULL * 24ULL);
    CHECK(pd_fast_ring_bytes(1024u) == 256ULL + 1024ULL * 24ULL);

    /* Aligned buffer for init/attach edge checks */
    uint64_t cap16_bytes = pd_fast_ring_bytes(16u);
    size_t buf_sz = (size_t)cap16_bytes + 128u;
    uint8_t* raw = (uint8_t*)aligned_alloc(64u, ((buf_sz + 63u) / 64u) * 64u);
    CHECK(raw != NULL);
    memset(raw, 0, ((buf_sz + 63u) / 64u) * 64u);

    /* Init failures */
    CHECK(pd_fast_ring_init(NULL, cap16_bytes, 16u) == NULL);
    CHECK(pd_fast_ring_init(raw + 8, cap16_bytes, 16u) == NULL);
    CHECK(pd_fast_ring_init(raw + 32, cap16_bytes, 16u) == NULL);
    CHECK(pd_fast_ring_init(raw, cap16_bytes - 1ULL, 16u) == NULL);
    CHECK(pd_fast_ring_init(raw, cap16_bytes, 8u) == NULL);
    CHECK(pd_fast_ring_init(raw, cap16_bytes, 24u) == NULL);

    /* Valid init + attach (exact size and larger buffer) */
    pd_fast_ring_t* ring = pd_fast_ring_init(raw, cap16_bytes + 64ULL, 16u);
    CHECK(ring != NULL);
    CHECK(pd_fast_ring_attach(raw, cap16_bytes + 64ULL) == ring);
    ring = pd_fast_ring_init(raw, cap16_bytes, 16u);
    CHECK(ring != NULL);
    CHECK(pd_fast_ring_attach(raw, cap16_bytes) == ring);
    CHECK(pd_fast_ring_attach(NULL, cap16_bytes) == NULL);
    CHECK(pd_fast_ring_attach(raw + 8, cap16_bytes) == NULL);
    CHECK(pd_fast_ring_attach(raw, sizeof(pd_fast_ring_t) - 1u) == NULL);
    CHECK(pd_fast_ring_attach(raw, cap16_bytes - 1ULL) == NULL);

    /* Corrupt header checks on attach / push / pop */
    pd_fast_msg_t msg = { .slot_id = 1u, .generation = 2u, .seq = 3ULL, .meta = 4ULL };
    pd_fast_msg_t out = {0};

    CHECK_EQ_I32(pd_fast_ring_push(NULL, &msg), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_fast_ring_push(ring, NULL), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_fast_ring_push((pd_fast_ring_t*)(void*)(raw + 8), &msg), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_fast_ring_pop(NULL, &out), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_fast_ring_pop(ring, NULL), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_fast_ring_pop((pd_fast_ring_t*)(void*)(raw + 8), &out), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_ERR_EMPTY);

    ring->magic ^= 1u;
    CHECK(pd_fast_ring_attach(raw, cap16_bytes) == NULL);
    CHECK_EQ_I32(pd_fast_ring_push(ring, &msg), PD_ERR_CORRUPT);
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_ERR_CORRUPT);
    ring->magic = PD_FAST_RING_MAGIC;

    ring->mask = 7u;
    CHECK(pd_fast_ring_attach(raw, cap16_bytes) == NULL);
    CHECK_EQ_I32(pd_fast_ring_push(ring, &msg), PD_ERR_CORRUPT);
    ring->mask = 15u;

    /* Corrupt head/tail difference > capacity */
    atomic_store(&ring->head, 100ULL);
    atomic_store(&ring->tail, 10ULL);
    CHECK_EQ_I32(pd_fast_ring_push(ring, &msg), PD_ERR_CORRUPT);
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_ERR_CORRUPT);

    /* Re-init clean ring */
    ring = pd_fast_ring_init(raw, cap16_bytes, 16u);
    CHECK(ring != NULL);

    /* Notifier validation edges */
    CHECK(pd_notifier_fd(NULL) == -1);
    pd_notifier_close(NULL);
    CHECK(pd_notifier_from_fd(-1) == NULL);

    int tmp_efd = eventfd(0u, 0); /* blocking initially; from_fd must enable O_NONBLOCK */
    CHECK(tmp_efd >= 0);
    pd_notifier_t* borrowed = pd_notifier_from_fd(tmp_efd);
    CHECK(borrowed != NULL);
    CHECK(pd_notifier_fd(borrowed) == tmp_efd);
    int fl = fcntl(tmp_efd, F_GETFL);
    CHECK(fl >= 0 && (fl & O_NONBLOCK) != 0);

    CHECK_EQ_I32(pd_notifier_wake(NULL, ring), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_notifier_wake(borrowed, NULL), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_notifier_wait(NULL, ring, 0), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_notifier_wait(borrowed, NULL, 0), PD_ERR_INVALID);
    CHECK_EQ_I32(pd_notifier_wait(borrowed, ring, -2), PD_ERR_INVALID);

    ring->magic = 0xDEADBEEFu;
    CHECK_EQ_I32(pd_notifier_wake(borrowed, ring), PD_ERR_CORRUPT);
    CHECK_EQ_I32(pd_notifier_wait(borrowed, ring, 0), PD_ERR_CORRUPT);
    ring->magic = PD_FAST_RING_MAGIC;

    CHECK_EQ_I32(pd_notifier_wait(borrowed, ring, 0), PD_ERR_EMPTY);

    /* Coalescing test: wait_pending == 0 -> 100 wakes cause 0 eventfd writes */
    for (int i = 0; i < 100; i++) {
        CHECK_EQ_I32(pd_notifier_wake(borrowed, ring), PD_OK);
    }
    uint64_t ev_val = 0ULL;
    errno = 0;
    CHECK(read(tmp_efd, &ev_val, sizeof(ev_val)) == -1 && errno == EAGAIN);

    /* Coalescing test: wait_pending == 1 -> 100 wakes cause exactly 1 eventfd write */
    atomic_store(&ring->wait_pending, 1u);
    for (int i = 0; i < 100; i++) {
        CHECK_EQ_I32(pd_notifier_wake(borrowed, ring), PD_OK);
    }
    CHECK(atomic_load(&ring->wait_pending) == 0u);
    CHECK(read(tmp_efd, &ev_val, sizeof(ev_val)) == (ssize_t)sizeof(ev_val));
    CHECK(ev_val == 1ULL);
    errno = 0;
    CHECK(read(tmp_efd, &ev_val, sizeof(ev_val)) == -1 && errno == EAGAIN);

    /* Stale eventfd token + timeout test: wait must drain stale token and wait full timeout */
    uint64_t stale = 5ULL;
    CHECK(write(tmp_efd, &stale, sizeof(stale)) == (ssize_t)sizeof(stale));
    uint64_t t0 = now_ns();
    CHECK_EQ_I32(pd_notifier_wait(borrowed, ring, 20), PD_ERR_EMPTY);
    uint64_t elapsed_ns = now_ns() - t0;
    CHECK(elapsed_ns >= 15000000ULL);
    CHECK(read(tmp_efd, &ev_val, sizeof(ev_val)) == -1 && errno == EAGAIN);

    /* Non-empty ring wait returns PD_OK immediately */
    CHECK_EQ_I32(pd_fast_ring_push(ring, &msg), PD_OK);
    CHECK_EQ_I32(pd_notifier_wait(borrowed, ring, 5000), PD_OK);
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_OK);
    CHECK(out.seq == msg.seq);

    /* borrowed notifier must not close tmp_efd on pd_notifier_close */
    pd_notifier_close(borrowed);
    CHECK(fcntl(tmp_efd, F_GETFD) >= 0);
    CHECK(close(tmp_efd) == 0);
    CHECK(pd_notifier_from_fd(tmp_efd) == NULL);

    /* Bad fd IO error on wake when wait_pending == 1 and on wait */
    int bad_efd = eventfd(0u, EFD_NONBLOCK | EFD_CLOEXEC);
    CHECK(bad_efd >= 0);
    pd_notifier_t* bad_n = pd_notifier_from_fd(bad_efd);
    CHECK(bad_n != NULL);
    CHECK(close(bad_efd) == 0);
    atomic_store(&ring->wait_pending, 1u);
    CHECK_EQ_I32(pd_notifier_wake(bad_n, ring), PD_ERR_IO);
    CHECK_EQ_I32(pd_notifier_wait(bad_n, ring, 50), PD_ERR_IO);
    pd_notifier_close(bad_n);

    /* Infinite wait (timeout_ms == -1) woken by producer thread */
    pd_notifier_t* n_inf = pd_notifier_create();
    CHECK(n_inf != NULL);
    delayed_wake_arg_t dw = { .notifier = n_inf, .ring = ring };
    pthread_t dw_tid;
    CHECK(pthread_create(&dw_tid, NULL, delayed_wake_thread, &dw) == 0);
    CHECK_EQ_I32(pd_notifier_wait(n_inf, ring, -1), PD_OK);
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_OK);
    CHECK(out.slot_id == 42u && out.generation == 7u && out.seq == 777ULL && out.meta == 888ULL);
    CHECK(pthread_join(dw_tid, NULL) == 0);
    pd_notifier_close(n_inf);

    free(raw);
}

static void test_ring_wraparound(void) {
    printf("[test] full/empty ring wraparound & uint64 index rollover...\n");

    uint64_t bytes = 0ULL;
    void* mem = alloc_aligned_ring_mem(16u, &bytes);
    pd_fast_ring_t* ring = pd_fast_ring_init(mem, bytes, 16u);
    CHECK(ring != NULL);

    /* Fill to exact capacity and verify overflow */
    for (uint32_t i = 0u; i < 16u; i++) {
        pd_fast_msg_t m = {
            .slot_id = i,
            .generation = i + 10u,
            .seq = (uint64_t)i + 1ULL,
            .meta = mix64((uint64_t)i + 1ULL)
        };
        CHECK_EQ_I32(pd_fast_ring_push(ring, &m), PD_OK);
    }
    pd_fast_msg_t extra = { .slot_id = 99u, .generation = 99u, .seq = 99ULL, .meta = 99ULL };
    CHECK_EQ_I32(pd_fast_ring_push(ring, &extra), PD_ERR_OVERFLOW);

    /* Drain completely and verify empty */
    for (uint32_t i = 0u; i < 16u; i++) {
        pd_fast_msg_t out = {0};
        CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_OK);
        CHECK(out.slot_id == i);
        CHECK(out.generation == i + 10u);
        CHECK(out.seq == (uint64_t)i + 1ULL);
        CHECK(out.meta == mix64((uint64_t)i + 1ULL));
    }
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &extra), PD_ERR_EMPTY);

    /* Sliding-window wraparound across 2,000 cycles */
    uint64_t pushed = 0ULL;
    uint64_t popped = 0ULL;
    for (uint32_t round = 0u; round < 2000u; round++) {
        uint32_t batch = (round % 15u) + 1u;
        for (uint32_t k = 0u; k < batch; k++) {
            uint64_t occupancy = pushed - popped;
            pd_fast_msg_t m = {
                .slot_id = (uint32_t)(pushed & 0xFFFFu),
                .generation = (uint32_t)(pushed >> 16) + 1u,
                .seq = pushed + 1ULL,
                .meta = mix64(pushed + 1ULL)
            };
            int32_t rc = pd_fast_ring_push(ring, &m);
            if (occupancy == 16ULL) {
                CHECK_EQ_I32(rc, PD_ERR_OVERFLOW);
                break;
            } else {
                CHECK_EQ_I32(rc, PD_OK);
                pushed++;
            }
        }

        uint32_t drain = (round % 13u) + 1u;
        for (uint32_t k = 0u; k < drain; k++) {
            pd_fast_msg_t out = {0};
            int32_t rc = pd_fast_ring_pop(ring, &out);
            if (popped == pushed) {
                CHECK_EQ_I32(rc, PD_ERR_EMPTY);
                break;
            } else {
                CHECK_EQ_I32(rc, PD_OK);
                CHECK(out.seq == popped + 1ULL);
                CHECK(out.slot_id == (uint32_t)(popped & 0xFFFFu));
                CHECK(out.generation == (uint32_t)(popped >> 16) + 1u);
                CHECK(out.meta == mix64(popped + 1ULL));
                popped++;
            }
        }
    }
    while (popped < pushed) {
        pd_fast_msg_t out = {0};
        CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_OK);
        CHECK(out.seq == popped + 1ULL);
        popped++;
    }
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &extra), PD_ERR_EMPTY);

    /* uint64_t head/tail rollover across UINT64_MAX -> 0 */
    ring = pd_fast_ring_init(mem, bytes, 16u);
    CHECK(ring != NULL);
    atomic_store(&ring->head, UINT64_MAX - 5ULL);
    atomic_store(&ring->tail, UINT64_MAX - 5ULL);
    for (uint32_t i = 0u; i < 16u; i++) {
        pd_fast_msg_t m = {
            .slot_id = i + 100u,
            .generation = i + 1u,
            .seq = 1000ULL + i,
            .meta = mix64(1000ULL + i)
        };
        CHECK_EQ_I32(pd_fast_ring_push(ring, &m), PD_OK);
    }
    CHECK_EQ_I32(pd_fast_ring_push(ring, &extra), PD_ERR_OVERFLOW);
    for (uint32_t i = 0u; i < 16u; i++) {
        pd_fast_msg_t out = {0};
        CHECK_EQ_I32(pd_fast_ring_pop(ring, &out), PD_OK);
        CHECK(out.slot_id == i + 100u);
        CHECK(out.generation == i + 1u);
        CHECK(out.seq == 1000ULL + i);
        CHECK(out.meta == mix64(1000ULL + i));
    }
    CHECK_EQ_I32(pd_fast_ring_pop(ring, &extra), PD_ERR_EMPTY);

    free(mem);
}

typedef struct stress_ctx {
    pd_fast_ring_t* ring;
    pd_notifier_t*  notifier;
    uint64_t        count;
    uint64_t        overflow_retries;
    uint64_t        wait_calls;
} stress_ctx_t;

static void* stress_producer_thread(void* arg) {
    stress_ctx_t* ctx = (stress_ctx_t*)arg;
    uint64_t retries = 0ULL;

    for (uint64_t i = 1ULL; i <= ctx->count; i++) {
        pd_fast_msg_t m = {
            .slot_id = (uint32_t)(i & 0xFFFu),
            .generation = (uint32_t)((i >> 12) + 1ULL),
            .seq = i,
            .meta = mix64(i)
        };
        for (;;) {
            int32_t rc = pd_fast_ring_push(ctx->ring, &m);
            if (rc == PD_OK) {
                break;
            }
            CHECK_EQ_I32(rc, PD_ERR_OVERFLOW);
            retries++;
            if ((retries & 15ULL) == 0ULL) {
                sched_yield();
            }
        }
        CHECK_EQ_I32(pd_notifier_wake(ctx->notifier, ctx->ring), PD_OK);
    }

    ctx->overflow_retries = retries;
    return NULL;
}

static void* stress_consumer_thread(void* arg) {
    stress_ctx_t* ctx = (stress_ctx_t*)arg;
    uint64_t waits = 0ULL;

    for (uint64_t expected = 1ULL; expected <= ctx->count; expected++) {
        pd_fast_msg_t out = {0};
        for (;;) {
            int32_t rc = pd_fast_ring_pop(ctx->ring, &out);
            if (rc == PD_OK) {
                break;
            }
            CHECK_EQ_I32(rc, PD_ERR_EMPTY);
            waits++;
            int32_t wrc = pd_notifier_wait(ctx->notifier, ctx->ring, 5000);
            CHECK_EQ_I32(wrc, PD_OK);
        }
        CHECK(out.seq == expected);
        CHECK(out.slot_id == (uint32_t)(expected & 0xFFFu));
        CHECK(out.generation == (uint32_t)((expected >> 12) + 1ULL));
        CHECK(out.meta == mix64(expected));
    }

    pd_fast_msg_t leftover = {0};
    CHECK_EQ_I32(pd_fast_ring_pop(ctx->ring, &leftover), PD_ERR_EMPTY);
    ctx->wait_calls = waits;
    return NULL;
}

static void test_thread_stress_1m(void) {
    const uint64_t kCount = 1000000ULL;
    printf("[test] 1,000,000-message SPSC thread stress test (cap=128)...\n");

    uint64_t bytes = 0ULL;
    void* mem = alloc_aligned_ring_mem(128u, &bytes);
    pd_fast_ring_t* ring = pd_fast_ring_init(mem, bytes, 128u);
    CHECK(ring != NULL);

    pd_notifier_t* notifier = pd_notifier_create();
    CHECK(notifier != NULL);

    stress_ctx_t ctx = {
        .ring = ring,
        .notifier = notifier,
        .count = kCount,
        .overflow_retries = 0ULL,
        .wait_calls = 0ULL
    };

    uint64_t t0 = now_ns();
    pthread_t prod;
    pthread_t cons;
    CHECK(pthread_create(&cons, NULL, stress_consumer_thread, &ctx) == 0);
    CHECK(pthread_create(&prod, NULL, stress_producer_thread, &ctx) == 0);
    CHECK(pthread_join(prod, NULL) == 0);
    CHECK(pthread_join(cons, NULL) == 0);
    uint64_t dt_ns = now_ns() - t0;

    double sec = (double)dt_ns / 1e9;
    double mps = (double)kCount / sec;
    printf("       delivered %" PRIu64 " msgs in %.3f s (%.2f M msg/s, waits=%" PRIu64 ", overflow_retries=%" PRIu64 ")\n",
           kCount, sec, mps / 1e6, ctx.wait_calls, ctx.overflow_retries);

    pd_notifier_close(notifier);
    free(mem);
}

static int cmp_u64(const void* a, const void* b) {
    uint64_t va = *(const uint64_t*)a;
    uint64_t vb = *(const uint64_t*)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

static void* map_shared_region(size_t bytes) {
    char tmpl[64];
    if (access("/dev/shm", W_OK | X_OK) == 0) {
        snprintf(tmpl, sizeof(tmpl), "/dev/shm/polydet_notify_XXXXXX");
    } else {
        snprintf(tmpl, sizeof(tmpl), "/tmp/polydet_notify_XXXXXX");
    }
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    CHECK(unlink(tmpl) == 0);
    CHECK(ftruncate(fd, (off_t)bytes) == 0);
    void* ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(close(fd) == 0);
    CHECK(ptr != MAP_FAILED);
    return ptr;
}

static void test_fork_mmap_roundtrip_latency(void) {
    const uint32_t kCap = 64u;
    const uint64_t kWarmup = 1000ULL;
    const uint64_t kIters = 20000ULL;
    printf("[test] fork() + mmap + inherited eventfd roundtrip latency (%" PRIu64 " iters)...\n",
           kIters);

    uint64_t ring_bytes = pd_fast_ring_bytes(kCap);
    CHECK(ring_bytes > 0ULL);
    uint64_t stride = ((ring_bytes + 63ULL) / 64ULL) * 64ULL;
    size_t shm_bytes = (size_t)(stride * 2ULL);

    void* shm = map_shared_region(shm_bytes);

    uint8_t* base = (uint8_t*)shm;
    pd_fast_ring_t* ring_p2c = pd_fast_ring_init(base, ring_bytes, kCap);
    pd_fast_ring_t* ring_c2p = pd_fast_ring_init(base + stride, ring_bytes, kCap);
    CHECK(ring_p2c != NULL && ring_c2p != NULL);

    pd_notifier_t* n_p2c = pd_notifier_create();
    pd_notifier_t* n_c2p = pd_notifier_create();
    CHECK(n_p2c != NULL && n_c2p != NULL);

    fflush(NULL);
    pid_t pid = fork();
    CHECK(pid >= 0);

    if (pid == 0) {
        pd_fast_ring_t* c_in = pd_fast_ring_attach(base, ring_bytes);
        pd_fast_ring_t* c_out = pd_fast_ring_attach(base + stride, ring_bytes);
        CHECK(c_in != NULL && c_out != NULL);

        pd_notifier_t* cn_in = pd_notifier_from_fd(pd_notifier_fd(n_p2c));
        pd_notifier_t* cn_out = pd_notifier_from_fd(pd_notifier_fd(n_c2p));
        CHECK(cn_in != NULL && cn_out != NULL);

        uint64_t total = kWarmup + kIters;
        for (uint64_t i = 0ULL; i < total; i++) {
            pd_fast_msg_t msg = {0};
            for (;;) {
                int32_t rc = pd_fast_ring_pop(c_in, &msg);
                if (rc == PD_OK) {
                    break;
                }
                CHECK_EQ_I32(rc, PD_ERR_EMPTY);
                CHECK_EQ_I32(pd_notifier_wait(cn_in, c_in, 5000), PD_OK);
            }
            CHECK(msg.seq == i);
            CHECK(msg.meta == mix64(i));

            msg.generation += 1u;
            CHECK_EQ_I32(pd_fast_ring_push(c_out, &msg), PD_OK);
            CHECK_EQ_I32(pd_notifier_wake(cn_out, c_out), PD_OK);
        }

        pd_notifier_close(cn_in);
        pd_notifier_close(cn_out);
        pd_notifier_close(n_p2c);
        pd_notifier_close(n_c2p);
        CHECK(munmap(shm, shm_bytes) == 0);
        exit(0);
    }

    uint64_t* samples = (uint64_t*)calloc((size_t)kIters, sizeof(uint64_t));
    CHECK(samples != NULL);

    uint64_t total = kWarmup + kIters;
    for (uint64_t i = 0ULL; i < total; i++) {
        pd_fast_msg_t ping = {
            .slot_id = (uint32_t)(i & 0x3Fu),
            .generation = 1u,
            .seq = i,
            .meta = mix64(i)
        };
        pd_fast_msg_t pong = {0};

        uint64_t t0 = now_ns();
        CHECK_EQ_I32(pd_fast_ring_push(ring_p2c, &ping), PD_OK);
        CHECK_EQ_I32(pd_notifier_wake(n_p2c, ring_p2c), PD_OK);

        for (;;) {
            int32_t rc = pd_fast_ring_pop(ring_c2p, &pong);
            if (rc == PD_OK) {
                break;
            }
            CHECK_EQ_I32(rc, PD_ERR_EMPTY);
            CHECK_EQ_I32(pd_notifier_wait(n_c2p, ring_c2p, 5000), PD_OK);
        }
        uint64_t t1 = now_ns();

        CHECK(pong.seq == i);
        CHECK(pong.generation == 2u);
        CHECK(pong.meta == mix64(i));

        if (i >= kWarmup) {
            samples[i - kWarmup] = t1 - t0;
        }
    }

    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    qsort(samples, (size_t)kIters, sizeof(uint64_t), cmp_u64);
    uint64_t sum_ns = 0ULL;
    for (uint64_t i = 0ULL; i < kIters; i++) {
        sum_ns += samples[i];
    }

    double p50_us = (double)samples[kIters / 2ULL] / 1000.0;
    double p99_us = (double)samples[(kIters * 99ULL) / 100ULL] / 1000.0;
    double min_us = (double)samples[0] / 1000.0;
    double max_us = (double)samples[kIters - 1ULL] / 1000.0;
    double mean_us = ((double)sum_ns / (double)kIters) / 1000.0;

    printf("       cross-process roundtrip latency: P50=%.2f us, P99=%.2f us, min=%.2f us, mean=%.2f us, max=%.2f us\n",
           p50_us, p99_us, min_us, mean_us, max_us);

    free(samples);
    pd_notifier_close(n_p2c);
    pd_notifier_close(n_c2p);
    CHECK(munmap(shm, shm_bytes) == 0);
}

int main(void) {
    int fds_before = count_open_fds();
    CHECK(fds_before >= 0);

    test_validation_and_edges();
    test_ring_wraparound();
    test_thread_stress_1m();
    test_fork_mmap_roundtrip_latency();

    int fds_after = count_open_fds();
    CHECK(fds_after == fds_before);
    printf("ALL NOTIFY TESTS PASSED (open fds: before=%d, after=%d)\n", fds_before, fds_after);
    return 0;
}

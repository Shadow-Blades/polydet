#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../polydet_internal.h"

#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static char g_test_dir[128];
static pid_t g_parent_pid = 0;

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
        snprintf(g_test_dir, sizeof(g_test_dir), "/dev/shm/polydet_adv_XXXXXX");
    } else {
        snprintf(g_test_dir, sizeof(g_test_dir), "/tmp/polydet_adv_XXXXXX");
    }
    CHECK(mkdtemp(g_test_dir) != NULL);
}

static void cleanup_test_dir_atexit(void) {
    if (g_parent_pid != 0 && getpid() != g_parent_pid) {
        return;
    }
    if (g_test_dir[0] != '\0') {
        (void)rmdir(g_test_dir);
        g_test_dir[0] = '\0';
    }
}

static void make_path(char* buf, size_t sz, const char* name) {
    int n = snprintf(buf, sz, "%s/%s", g_test_dir, name);
    CHECK(n > 0 && (size_t)n < sz);
}

static void sleep_us(uint64_t us) {
    struct timespec req;
    req.tv_sec = (time_t)(us / 1000000ULL);
    req.tv_nsec = (long)((us % 1000000ULL) * 1000ULL);
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {
    }
}

/* --------------------------------------------------------------------------
 * Test 1: Randomized SIGKILL mid-operation stress
 * -------------------------------------------------------------------------- */

static void on_sigalrm_deadlock(int sig) {
    (void)sig;
    static const char msg[] =
        "FATAL: SIGALRM deadlock timeout expired during SIGKILL recovery\n";
    ssize_t unused = write(STDERR_FILENO, msg, sizeof(msg) - 1u);
    (void)unused;
    _exit(99);
}

static void sigkill_child_worker(
    const char* arena_path,
    uint32_t actor_id,
    int ready_write_fd,
    uint64_t seed
) {
    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_open(arena_path, &err);
    if (!arena || err != PD_OK) {
        if (ready_write_fd >= 0) {
            (void)close(ready_write_fd);
        }
        if (err == PD_ERR_CORRUPT) {
            for (;;) {
                pause();
            }
        }
        _exit(2);
    }

    (void)pd_arena_register_actor(arena, actor_id, PD_RUNTIME_C);

    if (ready_write_fd >= 0) {
        uint8_t ready = 1u;
        ssize_t nw = write(ready_write_fd, &ready, 1u);
        (void)nw;
        (void)close(ready_write_fd);
    }

    uint64_t rng = seed;
    for (uint64_t iter = 0ULL; ; iter++) {
        uint32_t slot = 0u, gen = 0u;
        uint64_t sz = 64ULL + (pd_prng_next(&rng) % 8ULL) * 64ULL;

        int32_t rc = pd_buf_alloc(
            arena, actor_id, PD_RUNTIME_C, sz, PD_DTYPE_UINT8, 0u, NULL, NULL, &slot, &gen
        );
        if (rc == PD_ERR_CORRUPT) {
            for (;;) {
                pause();
            }
        }
        if (rc != PD_OK) {
            _exit(3);
        }

        uint64_t out_sz = 0ULL;
        uint8_t* ptr = (uint8_t*)pd_buf_data_ptr(arena, slot, gen, &out_sz);
        if (ptr && out_sz == sz) {
            memset(ptr, (int)(iter & 0xFFu), (size_t)sz);
        }

        uint64_t pub_seq = 0ULL;
        rc = pd_publish(
            arena, actor_id, PD_RUNTIME_C, slot, gen, 0ULL, "sigkill_stress", NULL, &pub_seq, NULL
        );
        if (rc == PD_ERR_CORRUPT) {
            for (;;) {
                pause();
            }
        }
        if (rc != PD_OK) {
            _exit(4);
        }

        rc = pd_buf_release(arena, actor_id, PD_RUNTIME_C, slot, gen, pub_seq, NULL);
        if (rc == PD_ERR_CORRUPT) {
            for (;;) {
                pause();
            }
        }
        if (rc != PD_OK) {
            _exit(5);
        }
    }
}

static bool verify_survivor_operations(pd_arena_t* arena) {
    int32_t hrc = pd_arena_verify_heap(arena);
    CHECK(hrc == PD_OK || hrc == PD_ERR_CORRUPT);

    pd_arena_stats_t st;
    int32_t src = pd_arena_stats(arena, &st);
    if (hrc == PD_ERR_CORRUPT) {
        CHECK(src == PD_ERR_CORRUPT);
        uint32_t bad_slot = 0u, bad_gen = 0u;
        CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 64ULL, PD_DTYPE_BYTES,
                           0u, NULL, NULL, &bad_slot, &bad_gen) == PD_ERR_CORRUPT);
        return false;
    }

    CHECK(src == PD_OK || src == PD_ERR_CORRUPT);
    if (src == PD_ERR_CORRUPT) {
        return false;
    }

    uint32_t s = 0u, g = 0u;
    int32_t arc = pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 128ULL, PD_DTYPE_UINT8,
                               0u, NULL, NULL, &s, &g);
    CHECK(arc == PD_OK || arc == PD_ERR_CORRUPT);
    if (arc == PD_ERR_CORRUPT) {
        return false;
    }

    uint64_t out_sz = 0ULL;
    uint8_t* p = (uint8_t*)pd_buf_data_ptr(arena, s, g, &out_sz);
    CHECK(p != NULL && out_sz == 128ULL);
    for (size_t i = 0; i < 128u; i++) {
        p[i] = (uint8_t)(i ^ 0xA5u);
    }

    uint64_t pseq = 0ULL;
    int32_t prc = pd_publish(arena, 1u, PD_RUNTIME_C, s, g, 0ULL, "survivor_ok", NULL, &pseq, NULL);
    CHECK(prc == PD_OK || prc == PD_ERR_CORRUPT);
    if (prc == PD_ERR_CORRUPT) {
        return false;
    }

    pd_buf_desc_t desc;
    int32_t irc = pd_buf_info(arena, s, &desc);
    CHECK(irc == PD_OK || irc == PD_ERR_CORRUPT);
    if (irc == PD_ERR_CORRUPT) {
        return false;
    }
    int32_t vrc = pd_verify_buf_crc(arena, s, g, desc.crc32c);
    CHECK(vrc == PD_OK || vrc == PD_ERR_CORRUPT);
    if (vrc == PD_ERR_CORRUPT) {
        return false;
    }

    int32_t rrc = pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, pseq, NULL);
    CHECK(rrc == PD_OK || rrc == PD_ERR_CORRUPT);
    if (rrc == PD_ERR_CORRUPT) {
        return false;
    }

    hrc = pd_arena_verify_heap(arena);
    CHECK(hrc == PD_OK || hrc == PD_ERR_CORRUPT);
    return (hrc == PD_OK);
}

static void test_randomized_sigkill_mid_operation(void) {
    printf("[test 1] randomized SIGKILL mid-operation stress...\n");

    struct sigaction sa;
    struct sigaction old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigalrm_deadlock;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    CHECK(sigaction(SIGALRM, &sa, &old_sa) == 0);

    char arena_path[256];
    make_path(arena_path, sizeof(arena_path), "sigkill_stress.arena");
    (void)pd_arena_unlink(arena_path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(arena_path, 4ULL * 1024ULL * 1024ULL, 512u, 0x77112233ULL, &err);
    CHECK(arena != NULL && err == PD_OK);
    CHECK_OK(pd_arena_register_actor(arena, 1u, PD_RUNTIME_C));

    uint64_t rng = 0x9A8B7C6D5E4F3021ULL;
    const uint32_t total_rounds = 24u;
    uint32_t survived_ok = 0u;
    uint32_t detected_corrupt = 0u;

    for (uint32_t round = 0u; round < total_rounds; round++) {
        bool use_two_children = (round >= 16u && round < 20u);
        bool wait_for_ready = (round < 20u);

        int pipe1[2] = { -1, -1 };
        int pipe2[2] = { -1, -1 };
        if (wait_for_ready) {
            CHECK(pipe(pipe1) == 0);
            if (use_two_children) {
                CHECK(pipe(pipe2) == 0);
            }
        }

        pid_t c1 = fork();
        CHECK(c1 >= 0);
        if (c1 == 0) {
            if (wait_for_ready) {
                (void)close(pipe1[0]);
                if (use_two_children) {
                    (void)close(pipe2[0]);
                    (void)close(pipe2[1]);
                }
            }
            sigkill_child_worker(arena_path, 2u + (round % 8u),
                                 wait_for_ready ? pipe1[1] : -1,
                                 pd_prng_next(&rng) ^ ((uint64_t)round + 1ULL));
            _exit(0);
        }

        pid_t c2 = -1;
        if (use_two_children) {
            c2 = fork();
            CHECK(c2 >= 0);
            if (c2 == 0) {
                (void)close(pipe1[0]);
                (void)close(pipe1[1]);
                (void)close(pipe2[0]);
                sigkill_child_worker(arena_path, 20u + (round % 8u),
                                     pipe2[1],
                                     pd_prng_next(&rng) ^ ((uint64_t)round + 100ULL));
                _exit(0);
            }
        }

        if (wait_for_ready) {
            (void)close(pipe1[1]);
            if (use_two_children) {
                (void)close(pipe2[1]);
            }
        }

        /* Bound every waiting / lock-recovery step with SIGALRM */
        alarm(5u);

        if (wait_for_ready) {
            uint8_t b = 0u;
            ssize_t nr = read(pipe1[0], &b, 1u);
            (void)close(pipe1[0]);
            CHECK(nr == 1);
            if (use_two_children) {
                ssize_t nr2 = read(pipe2[0], &b, 1u);
                (void)close(pipe2[0]);
                CHECK(nr2 == 1);
            }
        }

        /* Varied microsecond delays spanning 15 us .. 3000 us */
        uint64_t delay_us = 15ULL + (pd_prng_next(&rng) % 2985ULL);
        if ((round % 4u) == 0u) {
            delay_us = 15ULL + (round * 11ULL);
        }
        sleep_us(delay_us);

        CHECK(kill(c1, SIGKILL) == 0);

        if (use_two_children) {
            /* Let sibling contend on mutex right after c1's SIGKILL */
            sleep_us(50ULL + (pd_prng_next(&rng) % 450ULL));
            CHECK(kill(c2, SIGKILL) == 0);
        }

        int st1 = 0;
        CHECK(waitpid(c1, &st1, 0) == c1);
        CHECK(WIFSIGNALED(st1) && WTERMSIG(st1) == SIGKILL);

        if (use_two_children) {
            int st2 = 0;
            CHECK(waitpid(c2, &st2, 0) == c2);
            CHECK(WIFSIGNALED(st2) && WTERMSIG(st2) == SIGKILL);
        }

        bool ok = verify_survivor_operations(arena);
        alarm(0u);

        if (ok) {
            survived_ok++;
        } else {
            detected_corrupt++;
            pd_arena_close(arena);
            CHECK_OK(pd_arena_unlink(arena_path));
            arena = pd_arena_create(arena_path, 4ULL * 1024ULL * 1024ULL, 512u,
                                    0x77112233ULL + (uint64_t)round + 1ULL, &err);
            CHECK(arena != NULL && err == PD_OK);
            CHECK_OK(pd_arena_register_actor(arena, 1u, PD_RUNTIME_C));
        }
    }

    CHECK(survived_ok + detected_corrupt == total_rounds);
    printf("  rounds=%u survived_ok=%u detected_corrupt=%u (0 deadlocks)\n",
           total_rounds, survived_ok, detected_corrupt);

    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(arena_path));
    CHECK(sigaction(SIGALRM, &old_sa, NULL) == 0);
}

/* --------------------------------------------------------------------------
 * Test 2: Deterministic .pdtr binary mutation fuzzer (>= 500 mutations)
 * -------------------------------------------------------------------------- */

static void build_valid_multi_event_trace(const char* trace_path) {
    char arena_path[256];
    make_path(arena_path, sizeof(arena_path), "fuzz_seed.arena");
    (void)pd_arena_unlink(arena_path);

    int32_t err = PD_OK;
    pd_arena_t* a = pd_arena_create(arena_path, 1024ULL * 1024ULL, 128u, 0x517CC1B727220A95ULL, &err);
    CHECK(a != NULL && err == PD_OK);

    CHECK_OK(pd_arena_register_actor(a, 1u, PD_RUNTIME_C));
    CHECK_OK(pd_arena_register_actor(a, 2u, PD_RUNTIME_PYTHON));
    CHECK_OK(pd_arena_register_actor(a, 3u, PD_RUNTIME_RUBY));

    uint64_t prev_seq = 1ULL;
    for (uint32_t step = 0u; step < 5u; step++) {
        uint32_t s = 0u, g = 0u;
        int64_t shape[2] = { 2, 4 };
        CHECK_OK(pd_buf_alloc(a, 1u, PD_RUNTIME_C, 64ULL, PD_DTYPE_FLOAT64,
                              2u, shape, NULL, &s, &g));
        double* vals = (double*)pd_buf_data_ptr(a, s, g, NULL);
        CHECK(vals != NULL);
        for (int k = 0; k < 8; k++) {
            vals[k] = (double)(step * 8u + (uint32_t)k) * 1.25;
        }

        uint64_t pub_seq = 0ULL;
        uint64_t meta[2] = { (uint64_t)step, 0xCAFE0000ULL + (uint64_t)step };
        char tag[PD_TAG_LEN];
        snprintf(tag, sizeof(tag), "step_%u", step);
        CHECK_OK(pd_publish(a, 1u, PD_RUNTIME_C, s, g, prev_seq, tag, meta, &pub_seq, NULL));

        CHECK_OK(pd_buf_acquire(a, s, g));
        uint64_t cons_seq = 0ULL;
        CHECK_OK(pd_log_event(a, 2u, PD_RUNTIME_PYTHON, PD_OP_BUF_CONSUME,
                              s, g, pub_seq, "consume", meta, &cons_seq, NULL));

        uint64_t rel1_seq = 0ULL;
        CHECK_OK(pd_buf_release(a, 2u, PD_RUNTIME_PYTHON, s, g, cons_seq, &rel1_seq));

        uint64_t custom_seq = 0ULL;
        CHECK_OK(pd_log_event(a, 3u, PD_RUNTIME_RUBY, PD_OP_CUSTOM,
                              UINT32_MAX, 0u, rel1_seq, "ruby_custom", meta, &custom_seq, NULL));

        uint64_t rel2_seq = 0ULL;
        CHECK_OK(pd_buf_release(a, 1u, PD_RUNTIME_C, s, g, custom_seq, &rel2_seq));
        prev_seq = rel2_seq;
    }

    CHECK_OK(pd_log_event(a, 1u, PD_RUNTIME_C, PD_OP_CHECKPOINT,
                          UINT32_MAX, 0u, prev_seq, "final_ckpt", NULL, NULL, NULL));

    pd_verify_report_t rep;
    CHECK_OK(pd_trace_verify_arena(a, &rep));
    CHECK(rep.event_count == 32ULL);
    CHECK_OK(pd_trace_export(a, trace_path));

    uint64_t r_cnt = 0ULL, r_hash = 0ULL;
    CHECK_OK(pd_trace_replay_file(trace_path, &r_cnt, &r_hash, &rep));
    CHECK(r_cnt == 32ULL);
    CHECK(r_hash == rep.final_state_hash);

    pd_arena_close(a);
    CHECK_OK(pd_arena_unlink(arena_path));
}

static void write_file_bytes(const char* path, const uint8_t* buf, size_t len) {
    FILE* fp = fopen(path, "wb");
    CHECK(fp != NULL);
    if (len > 0u) {
        CHECK(fwrite(buf, 1u, len, fp) == len);
    }
    CHECK(fflush(fp) == 0);
    CHECK(fclose(fp) == 0);
}

static void verify_mutation_rejected(
    const char* mut_path,
    const uint8_t* mut_buf,
    size_t mut_len,
    uint32_t case_id
) {
    write_file_bytes(mut_path, mut_buf, mut_len);

    pd_verify_report_t vrep;
    memset(&vrep, 0xA5, sizeof(vrep));
    int32_t vrc = pd_trace_verify_file(mut_path, &vrep);
    if (vrc == PD_OK) {
        fprintf(stderr, "FAIL: mutation case_id=%u (len=%zu) unexpectedly returned PD_OK\n",
                case_id, mut_len);
        exit(1);
    }
    CHECK(vrep.status == vrc);

    uint64_t replayed_events = 12345ULL;
    uint64_t replayed_hash = 67890ULL;
    pd_verify_report_t rrep;
    memset(&rrep, 0x5A, sizeof(rrep));
    int32_t rrc = pd_trace_replay_file(mut_path, &replayed_events, &replayed_hash, &rrep);
    CHECK(rrc == vrc);
    CHECK(rrc != PD_OK);
    CHECK(replayed_events == 0ULL);
    CHECK(replayed_hash == 0ULL);
    CHECK(rrep.status == rrc);

    if ((case_id % 25u) == 0u) {
        CHECK(pd_trace_verify_file(mut_path, NULL) == vrc);
        CHECK(pd_trace_replay_file(mut_path, NULL, NULL, NULL) == vrc);
    }
}

static void recompute_trace_hashes(uint8_t* buf, size_t len) {
    CHECK(len >= sizeof(pd_trace_file_header_t));
    pd_trace_file_header_t thdr;
    memcpy(&thdr, buf, sizeof(thdr));

    uint64_t prng_s = thdr.seed;
    uint64_t h = pd_prng_next(&prng_s);
    size_t ev_count = (len - sizeof(pd_trace_file_header_t)) / sizeof(pd_event_t);
    for (size_t i = 0u; i < ev_count; i++) {
        pd_event_t ev;
        size_t off = sizeof(pd_trace_file_header_t) + i * sizeof(pd_event_t);
        memcpy(&ev, buf + off, sizeof(ev));
        h = pd_state_hash_step(h, &ev);
        ev.state_hash = h;
        memcpy(buf + off, &ev, sizeof(ev));
    }

    thdr.final_state_hash = h;
    thdr.header_crc32c = 0u;
    thdr.header_crc32c = pd_crc32c(&thdr, sizeof(thdr));
    memcpy(buf, &thdr, sizeof(thdr));
}

static void test_pdtr_binary_mutation_fuzzer(void) {
    printf("[test 2] deterministic .pdtr binary mutation fuzzer...\n");

    char good_path[256];
    char mut_path[256];
    make_path(good_path, sizeof(good_path), "good.pdtr");
    make_path(mut_path, sizeof(mut_path), "mutated.pdtr");
    (void)unlink(good_path);
    (void)unlink(mut_path);

    build_valid_multi_event_trace(good_path);

    FILE* fp = fopen(good_path, "rb");
    CHECK(fp != NULL);
    CHECK(fseek(fp, 0, SEEK_END) == 0);
    long fsz_long = ftell(fp);
    CHECK(fsz_long > (long)sizeof(pd_trace_file_header_t));
    CHECK(fseek(fp, 0, SEEK_SET) == 0);
    size_t orig_len = (size_t)fsz_long;

    uint8_t* orig_buf = malloc(orig_len);
    uint8_t* work_buf = malloc(orig_len + 4096u);
    CHECK(orig_buf != NULL && work_buf != NULL);
    CHECK(fread(orig_buf, 1u, orig_len, fp) == orig_len);
    CHECK(fclose(fp) == 0);

    pd_trace_file_header_t orig_hdr;
    memcpy(&orig_hdr, orig_buf, sizeof(orig_hdr));
    CHECK(orig_hdr.magic == PD_TRACE_MAGIC);
    CHECK(orig_hdr.event_count == 32ULL);

    uint64_t rng = 0xF022B17F1190C0DEULL;
    uint32_t total_cases = 0u;

    /* Bucket A (144 cases): Header bit flips & multi-byte overwrites */
    for (uint32_t i = 0u; i < 48u; i++) {
        memcpy(work_buf, orig_buf, orig_len);
        work_buf[i] ^= (uint8_t)(1u << (i % 8u));
        verify_mutation_rejected(mut_path, work_buf, orig_len, total_cases++);
    }
    for (uint32_t i = 0u; i < 96u; i++) {
        memcpy(work_buf, orig_buf, orig_len);
        uint32_t flips = 1u + (uint32_t)(pd_prng_next(&rng) % 4u);
        for (uint32_t f = 0u; f < flips; f++) {
            size_t pos = (size_t)(pd_prng_next(&rng) % sizeof(pd_trace_file_header_t));
            uint8_t mask = (uint8_t)(1u + (pd_prng_next(&rng) % 255u));
            work_buf[pos] ^= mask;
        }
        if (memcmp(work_buf, orig_buf, orig_len) == 0) {
            work_buf[0] ^= 0x80u;
        }
        verify_mutation_rejected(mut_path, work_buf, orig_len, total_cases++);
    }

    /* Bucket B (240 cases): Event record bit flips & hash-consistent semantic forgeries */
    size_t hdr_sz = sizeof(pd_trace_file_header_t);
    size_t ev_area = orig_len - hdr_sz;
    for (uint32_t i = 0u; i < 216u; i++) {
        memcpy(work_buf, orig_buf, orig_len);
        uint32_t flips = 1u + (uint32_t)(pd_prng_next(&rng) % 3u);
        for (uint32_t f = 0u; f < flips; f++) {
            size_t pos = hdr_sz + (size_t)(pd_prng_next(&rng) % ev_area);
            uint8_t mask = (uint8_t)(1u << (pd_prng_next(&rng) % 8u));
            work_buf[pos] ^= mask;
        }
        if (memcmp(work_buf, orig_buf, orig_len) == 0) {
            work_buf[hdr_sz] ^= 0x01u;
        }
        verify_mutation_rejected(mut_path, work_buf, orig_len, total_cases++);
    }

    /* Hash-consistent semantic mutations (24 cases) */
    for (uint32_t i = 0u; i < 24u; i++) {
        memcpy(work_buf, orig_buf, orig_len);
        size_t ev_idx = 1u + (size_t)(i % (size_t)(orig_hdr.event_count - 1ULL));
        size_t off = hdr_sz + ev_idx * sizeof(pd_event_t);
        pd_event_t ev;
        memcpy(&ev, work_buf + off, sizeof(ev));

        switch (i % 8u) {
            case 0:
                ev.op = 999u; /* invalid opcode */
                break;
            case 1:
                ev.op = PD_OP_ARENA_INIT; /* init after idx 0 */
                break;
            case 2:
                ev.op = PD_OP_BUF_ALLOC;
                ev.slot_id = PD_MAX_SLOTS; /* out-of-bounds slot_id */
                break;
            case 3:
                ev.op = PD_OP_BUF_PUBLISH;
                ev.slot_id = 4000u; /* free slot publish */
                ev.generation = 1u;
                break;
            case 4:
                ev.op = PD_OP_BUF_RELEASE;
                ev.slot_id = 4000u; /* free slot release */
                ev.generation = 1u;
                break;
            case 5:
                ev.prev_causal_seq = ev.seq; /* causal parent >= seq */
                break;
            case 6:
                ev.lamport_ts = 1ULL; /* non-monotonic lamport_ts */
                break;
            default:
                ev.reserved[0] = 0xAAu; /* non-zero reserved bytes */
                break;
        }

        memcpy(work_buf + off, &ev, sizeof(ev));
        recompute_trace_hashes(work_buf, orig_len);
        verify_mutation_rejected(mut_path, work_buf, orig_len, total_cases++);
    }

    /* Bucket C (100 cases): Truncations at boundary & PRNG lengths */
    static const size_t boundary_truncs[] = {
        0u, 1u, 3u, 4u, 7u, 8u, 15u, 16u, 31u, 47u, 48u, 49u,
        sizeof(pd_trace_file_header_t) + 1u,
        sizeof(pd_trace_file_header_t) + sizeof(pd_event_t) - 1u,
        sizeof(pd_trace_file_header_t) + sizeof(pd_event_t),
        sizeof(pd_trace_file_header_t) + 2u * sizeof(pd_event_t) - 10u
    };
    const size_t n_boundary_trunc = sizeof(boundary_truncs) / sizeof(boundary_truncs[0]);
    for (uint32_t i = 0u; i < 100u; i++) {
        size_t trunc_len = 0u;
        if (i < n_boundary_trunc && boundary_truncs[i] < orig_len) {
            trunc_len = boundary_truncs[i];
        } else {
            trunc_len = (size_t)(pd_prng_next(&rng) % orig_len);
        }
        memcpy(work_buf, orig_buf, trunc_len);
        verify_mutation_rejected(mut_path, work_buf, trunc_len, total_cases++);
    }

    /* Bucket D (80 cases): Extensions with garbage bytes & trailing duplicated events */
    static const size_t boundary_exts[] = {
        1u, 2u, 4u, 8u, 16u, 63u, 64u, 127u, 128u, 129u, 256u, 512u, 1024u
    };
    const size_t n_boundary_ext = sizeof(boundary_exts) / sizeof(boundary_exts[0]);
    for (uint32_t i = 0u; i < 80u; i++) {
        size_t extra = (i < n_boundary_ext)
            ? boundary_exts[i]
            : (1u + (size_t)(pd_prng_next(&rng) % 512u));
        memcpy(work_buf, orig_buf, orig_len);
        for (size_t k = 0u; k < extra; k++) {
            work_buf[orig_len + k] = (uint8_t)(pd_prng_next(&rng) & 0xFFu);
        }
        if (i == 79u && extra >= sizeof(pd_event_t)) {
            memcpy(work_buf + orig_len, orig_buf + hdr_sz, sizeof(pd_event_t));
        }
        verify_mutation_rejected(mut_path, work_buf, orig_len + extra, total_cases++);
    }

    /* Bucket E (86 cases): Extreme event_count & header fields (raw and CRC-recomputed) */
    static const uint64_t extreme_counts[] = {
        0ULL,
        1ULL,
        31ULL,
        33ULL,
        0xFFFFFFFFULL,
        (uint64_t)INT32_MAX,
        (uint64_t)INT64_MAX,
        (UINT64_MAX - sizeof(pd_trace_file_header_t)) / sizeof(pd_event_t),
        (UINT64_MAX - sizeof(pd_trace_file_header_t)) / sizeof(pd_event_t) + 1ULL,
        UINT64_MAX / sizeof(pd_event_t),
        UINT64_MAX,
        1ULL << 40,
        1ULL << 56,
        1ULL << 62,
        1ULL << 63
    };
    const size_t n_extreme = sizeof(extreme_counts) / sizeof(extreme_counts[0]);
    for (size_t i = 0u; i < n_extreme * 2u; i++) {
        memcpy(work_buf, orig_buf, orig_len);
        pd_trace_file_header_t th;
        memcpy(&th, work_buf, sizeof(th));
        th.event_count = extreme_counts[i / 2u];
        if ((i % 2u) == 1u) {
            th.header_crc32c = 0u;
            th.header_crc32c = pd_crc32c(&th, sizeof(th));
        }
        memcpy(work_buf, &th, sizeof(th));
        verify_mutation_rejected(mut_path, work_buf, orig_len, total_cases++);
    }
    for (uint32_t i = 0u; i < 56u; i++) {
        memcpy(work_buf, orig_buf, orig_len);
        pd_trace_file_header_t th;
        memcpy(&th, work_buf, sizeof(th));
        switch (i % 7u) {
            case 0:
                th.event_count = pd_prng_next(&rng) | (1ULL << 60);
                break;
            case 1:
                th.first_seq = (i == 1u) ? 0ULL : (2ULL + (pd_prng_next(&rng) % 100ULL));
                break;
            case 2:
                th.abi_version = (i == 2u) ? 0u : (2u + (uint32_t)(pd_prng_next(&rng) % 100u));
                break;
            case 3:
                th.magic = PD_MAGIC;
                break;
            case 4:
                th.seed ^= (1ULL << (pd_prng_next(&rng) % 64u));
                break;
            case 5:
                th.final_state_hash ^= (1ULL << (pd_prng_next(&rng) % 64u));
                break;
            default:
                th.reserved = 1u + (uint32_t)(pd_prng_next(&rng) & 0xFFFFu);
                break;
        }
        /* For th.reserved (switch case 6), keep original header_crc32c so CRC fails */
        if ((i & 1u) == 0u && (i % 7u) != 6u) {
            th.header_crc32c = 0u;
            th.header_crc32c = pd_crc32c(&th, sizeof(th));
        }
        memcpy(work_buf, &th, sizeof(th));
        verify_mutation_rejected(mut_path, work_buf, orig_len, total_cases++);
    }

    /* Bucket F (20 cases): Garbage / zero-filled / 0xFF-filled files */
    static const size_t garbage_sizes[] = { 0u, 16u, 48u, 176u, 1024u };
    for (uint32_t i = 0u; i < 20u; i++) {
        size_t sz = garbage_sizes[i % 5u];
        for (size_t k = 0u; k < sz; k++) {
            if (i < 5u) {
                work_buf[k] = 0x00u;
            } else if (i < 10u) {
                work_buf[k] = 0xFFu;
            } else {
                work_buf[k] = (uint8_t)(pd_prng_next(&rng) & 0xFFu);
            }
        }
        verify_mutation_rejected(mut_path, work_buf, sz, total_cases++);
    }

    CHECK(total_cases >= 500u);

    /* Ensure original valid trace still verifies cleanly and invalid paths are rejected */
    pd_verify_report_t ok_rep;
    CHECK_OK(pd_trace_verify_file(good_path, &ok_rep));
    CHECK(ok_rep.event_count == 32ULL);
    CHECK(pd_trace_verify_file(NULL, &ok_rep) == PD_ERR_INVALID);
    CHECK(pd_trace_verify_file("", &ok_rep) == PD_ERR_INVALID);
    CHECK(pd_trace_verify_file(mut_path, &ok_rep) != PD_OK);
    (void)unlink(mut_path);
    CHECK(pd_trace_verify_file(mut_path, &ok_rep) == PD_ERR_NOENT);
    (void)unlink(good_path);

    free(work_buf);
    free(orig_buf);
    printf("  verified %u distinct .pdtr binary mutations rejected cleanly\n", total_cases);
}

/* --------------------------------------------------------------------------
 * Test 3: 4,096-slot exhaustion, checkerboard coalescing, gen & ring wrap
 * -------------------------------------------------------------------------- */

static void test_4096_slot_exhaustion_and_checkerboard(void) {
    printf("[test 3a] 4,096-slot exhaustion & checkerboard coalescing...\n");

    char arena_path[256];
    make_path(arena_path, sizeof(arena_path), "exhaust_4096.arena");
    (void)pd_arena_unlink(arena_path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(arena_path, 4ULL * 1024ULL * 1024ULL, 256u, 0x4096ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    pd_arena_stats_t init_st;
    CHECK_OK(pd_arena_stats(arena, &init_st));
    CHECK(init_st.total_slots == PD_MAX_SLOTS);
    CHECK(init_st.active_slots == 0u);
    CHECK(init_st.data_used == 0ULL);
    CHECK(init_st.free_bytes == init_st.data_capacity);

    uint32_t* slots = calloc(PD_MAX_SLOTS, sizeof(uint32_t));
    uint32_t* gens = calloc(PD_MAX_SLOTS, sizeof(uint32_t));
    bool* seen = calloc(PD_MAX_SLOTS, sizeof(bool));
    CHECK(slots != NULL && gens != NULL && seen != NULL);

    for (uint32_t i = 0u; i < PD_MAX_SLOTS; i++) {
        uint64_t sz = 64ULL + ((uint64_t)(i % 4u) * 32ULL);
        CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, sz, PD_DTYPE_UINT8,
                              0u, NULL, NULL, &slots[i], &gens[i]));
        CHECK(slots[i] < PD_MAX_SLOTS);
        CHECK(!seen[slots[i]]);
        seen[slots[i]] = true;

        uint64_t out_sz = 0ULL;
        uint8_t* ptr = (uint8_t*)pd_buf_data_ptr(arena, slots[i], gens[i], &out_sz);
        CHECK(ptr != NULL && out_sz == sz);
        CHECK(((uintptr_t)ptr % 64u) == 0u);
        ptr[0] = (uint8_t)(i & 0xFFu);
        ptr[sz - 1u] = (uint8_t)((i >> 4) & 0xFFu);
    }

    pd_arena_stats_t full_st;
    CHECK_OK(pd_arena_stats(arena, &full_st));
    CHECK(full_st.active_slots == PD_MAX_SLOTS);
    CHECK_OK(pd_arena_verify_heap(arena));

    /* 4,097th allocation must fail with PD_ERR_NOMEM */
    uint32_t extra_slot = 0u, extra_gen = 0u;
    CHECK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 1ULL, PD_DTYPE_BYTES,
                       0u, NULL, NULL, &extra_slot, &extra_gen) == PD_ERR_NOMEM);
    CHECK_OK(pd_arena_verify_heap(arena));

    /* Checkerboard release: free all odd slots first, then all even slots */
    for (uint32_t i = 1u; i < PD_MAX_SLOTS; i += 2u) {
        CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slots[i], gens[i], 0ULL, NULL));
    }
    pd_arena_stats_t half_st;
    CHECK_OK(pd_arena_stats(arena, &half_st));
    CHECK(half_st.active_slots == PD_MAX_SLOTS / 2u);
    CHECK_OK(pd_arena_verify_heap(arena));

    for (uint32_t i = 0u; i < PD_MAX_SLOTS; i += 2u) {
        CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slots[i], gens[i], 0ULL, NULL));
    }

    pd_arena_stats_t empty_st;
    CHECK_OK(pd_arena_stats(arena, &empty_st));
    CHECK(empty_st.active_slots == 0u);
    CHECK(empty_st.data_used == 0ULL);
    CHECK(empty_st.free_bytes == empty_st.data_capacity);
    CHECK(empty_st.data_capacity == init_st.data_capacity);
    CHECK_OK(pd_arena_verify_heap(arena));

    /* Single allocation of data_capacity - 128 bytes proves 100% coalescing */
    uint32_t big_slot = 0u, big_gen = 0u;
    uint64_t big_req = empty_st.data_capacity - 128ULL;
    CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, big_req, PD_DTYPE_BYTES,
                          0u, NULL, NULL, &big_slot, &big_gen));

    uint64_t big_sz = 0ULL;
    uint8_t* big_ptr = (uint8_t*)pd_buf_data_ptr(arena, big_slot, big_gen, &big_sz);
    CHECK(big_ptr != NULL && big_sz == big_req);
    big_ptr[0] = 0xAAu;
    big_ptr[big_sz - 1u] = 0x55u;

    uint64_t big_pub_seq = 0ULL;
    CHECK_OK(pd_publish(arena, 1u, PD_RUNTIME_C, big_slot, big_gen, 0ULL, "coalesced_max",
                        NULL, &big_pub_seq, NULL));
    pd_buf_desc_t big_desc;
    CHECK_OK(pd_buf_info(arena, big_slot, &big_desc));
    CHECK_OK(pd_verify_buf_crc(arena, big_slot, big_gen, big_desc.crc32c));
    CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, big_slot, big_gen, big_pub_seq, NULL));

    CHECK_OK(pd_arena_stats(arena, &empty_st));
    CHECK(empty_st.active_slots == 0u);
    CHECK(empty_st.data_used == 0ULL);
    CHECK(empty_st.free_bytes == empty_st.data_capacity);
    CHECK_OK(pd_arena_verify_heap(arena));

    free(seen);
    free(gens);
    free(slots);
    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(arena_path));
}

static void test_generation_wraparound_and_reuse_stress(void) {
    printf("[test 3b] generation wraparound & 500-cycle reuse stress on slot 0...\n");

    char arena_path[256];
    make_path(arena_path, sizeof(arena_path), "gen_stress.arena");
    (void)pd_arena_unlink(arena_path);

    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(arena_path, 1024ULL * 1024ULL, 2048u, 0xBEEF0001ULL, &err);
    CHECK(arena != NULL && err == PD_OK);

    for (uint32_t cycle = 0u; cycle < 500u; cycle++) {
        uint32_t slot = UINT32_MAX, gen = 0u;
        CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 128ULL, PD_DTYPE_UINT8,
                              0u, NULL, NULL, &slot, &gen));
        CHECK(slot == 0u);
        CHECK(gen == cycle + 1u);

        uint8_t* ptr = (uint8_t*)pd_buf_data_ptr(arena, slot, gen, NULL);
        CHECK(ptr != NULL);
        memset(ptr, (int)(cycle & 0xFFu), 128u);

        if (cycle > 0u) {
            CHECK(pd_buf_data_ptr(arena, 0u, cycle, NULL) == NULL);
            CHECK(pd_buf_acquire(arena, 0u, cycle) == PD_ERR_STALE_GEN);
            CHECK(pd_buf_acquire(arena, 0u, 1u) == PD_ERR_STALE_GEN);
            CHECK(pd_publish(arena, 1u, PD_RUNTIME_C, 0u, cycle, 0ULL, "stale", NULL, NULL, NULL) == PD_ERR_STALE_GEN);
            CHECK(pd_buf_release(arena, 1u, PD_RUNTIME_C, 0u, cycle, 0ULL, NULL) == PD_ERR_STALE_GEN);
        }

        uint64_t pub_seq = 0ULL;
        CHECK_OK(pd_publish(arena, 1u, PD_RUNTIME_C, slot, gen, 0ULL, "gen_cycle", NULL, &pub_seq, NULL));
        pd_buf_desc_t d;
        CHECK_OK(pd_buf_info(arena, slot, &d));
        CHECK_OK(pd_verify_buf_crc(arena, slot, gen, d.crc32c));
        CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, slot, gen, pub_seq, NULL));

        CHECK(pd_buf_data_ptr(arena, 0u, gen, NULL) == NULL);
        CHECK(pd_buf_acquire(arena, 0u, gen) == PD_ERR_STALE_GEN);
        CHECK(pd_buf_release(arena, 1u, PD_RUNTIME_C, 0u, gen, 0ULL, NULL) == PD_ERR_STALE_GEN);
        CHECK(pd_log_event(arena, 1u, PD_RUNTIME_C, PD_OP_BUF_CONSUME,
                           0u, gen, 0ULL, "stale_cons", NULL, NULL, NULL) == PD_ERR_STALE_GEN);
    }

    pd_verify_report_t rep;
    CHECK_OK(pd_trace_verify_arena(arena, &rep));
    CHECK(rep.event_count == 1501ULL);
    CHECK_OK(pd_arena_verify_heap(arena));

    /* Explicit UINT32_MAX -> 1 wraparound check (must skip generation 0) */
    arena->slots[0].generation = UINT32_MAX - 1u;

    uint32_t expected_gens[4] = { UINT32_MAX - 1u, UINT32_MAX, 1u, 2u };
    for (int i = 0; i < 4; i++) {
        uint32_t s = UINT32_MAX, g = 0u;
        CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 64ULL, PD_DTYPE_BYTES,
                              0u, NULL, NULL, &s, &g));
        CHECK(s == 0u);
        CHECK(g == expected_gens[i]);
        CHECK(g != 0u);
        CHECK(pd_buf_acquire(arena, 0u, 0u) == PD_ERR_STALE_GEN);
        CHECK_OK(pd_publish(arena, 1u, PD_RUNTIME_C, s, g, 0ULL, "wrap_gen", NULL, NULL, NULL));
        CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, 0ULL, NULL));
        CHECK(pd_buf_acquire(arena, 0u, g) == PD_ERR_STALE_GEN);
    }

    CHECK_OK(pd_arena_verify_heap(arena));
    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(arena_path));
}

static void test_ring_wraparound_10000_events(void) {
    printf("[test 3c] ring wraparound integrity across 10,000+ events...\n");

    char arena_path[256];
    char trace_path[256];
    make_path(arena_path, sizeof(arena_path), "ring_10k.arena");
    make_path(trace_path, sizeof(trace_path), "ring_10k.pdtr");
    (void)pd_arena_unlink(arena_path);
    (void)unlink(trace_path);

    const uint64_t seed = 0x10000ULL;
    const uint32_t ring_cap = PD_MIN_RING_CAP; /* 64 */
    int32_t err = PD_OK;
    pd_arena_t* arena = pd_arena_create(arena_path, 1024ULL * 1024ULL, ring_cap, seed, &err);
    CHECK(arena != NULL && err == PD_OK);

    uint64_t prng_s = seed;
    uint64_t shadow_hash = pd_prng_next(&prng_s);
    uint64_t shadow_seq = 0ULL;
    uint64_t prev_lamport = 0ULL;

    pd_event_t ev;
    uint64_t live_cursor = 0ULL;
    uint64_t stale_cursor = 0ULL;

    /* Consume event 1 (PD_OP_ARENA_INIT) first */
    CHECK_OK(pd_consume_next(arena, 2u, PD_RUNTIME_PYTHON, &live_cursor, &ev));
    CHECK(ev.seq == 1ULL && ev.op == PD_OP_ARENA_INIT);
    shadow_seq = 1ULL;
    shadow_hash = pd_state_hash_step(shadow_hash, &ev);
    CHECK(ev.state_hash == shadow_hash);
    prev_lamport = ev.lamport_ts;

    uint64_t last_seq = 1ULL;
    uint32_t emitted = 0u;
    const uint32_t target_events = 10000u;

    while (emitted < target_events) {
        if ((emitted % 25u) == 0u && emitted + 3u <= target_events) {
            uint32_t s = 0u, g = 0u;
            CHECK_OK(pd_buf_alloc(arena, 1u, PD_RUNTIME_C, 128ULL, PD_DTYPE_UINT8,
                                  0u, NULL, NULL, &s, &g));
            uint8_t* ptr = (uint8_t*)pd_buf_data_ptr(arena, s, g, NULL);
            CHECK(ptr != NULL);
            memset(ptr, (int)(emitted & 0xFFu), 128u);

            uint64_t pseq = 0ULL;
            CHECK_OK(pd_publish(arena, 1u, PD_RUNTIME_C, s, g, last_seq, "ring_pub", NULL, &pseq, NULL));
            CHECK_OK(pd_buf_release(arena, 1u, PD_RUNTIME_C, s, g, pseq, &last_seq));
            emitted += 3u;
        } else {
            /* Alternate causal parent between recent last_seq and evicted seq 1 */
            uint64_t causal_ref = ((emitted % 7u) == 0u) ? 1ULL : last_seq;
            uint64_t meta[2] = { (uint64_t)emitted, causal_ref };
            uint32_t op = ((emitted % 5u) == 0u) ? PD_OP_CHECKPOINT : PD_OP_CUSTOM;
            CHECK_OK(pd_log_event(arena, 1u, PD_RUNTIME_C, op, UINT32_MAX, 0u,
                                  causal_ref, "ring_tick", meta, &last_seq, NULL));
            emitted += 1u;
        }

        /* Drain live consumer periodically so it stays within the 64-event window */
        if ((emitted % 16u) == 0u || emitted >= target_events) {
            while (pd_consume_next(arena, 2u, PD_RUNTIME_PYTHON, &live_cursor, &ev) == PD_OK) {
                shadow_seq++;
                CHECK(ev.seq == shadow_seq);
                CHECK(ev.lamport_ts > prev_lamport);
                prev_lamport = ev.lamport_ts;
                shadow_hash = pd_state_hash_step(shadow_hash, &ev);
                CHECK(ev.state_hash == shadow_hash);
            }
        }
    }

    uint64_t total_events = pd_event_count(arena);
    CHECK(total_events == 1ULL + (uint64_t)target_events);
    CHECK(shadow_seq == total_events);
    CHECK(live_cursor == total_events);
    CHECK(pd_consume_next(arena, 2u, PD_RUNTIME_PYTHON, &live_cursor, &ev) == PD_ERR_EMPTY);

    /* Stale lagging consumer must detect ring overflow */
    CHECK(pd_consume_next(arena, 3u, PD_RUNTIME_RUBY, &stale_cursor, &ev) == PD_ERR_OVERFLOW);

    /* Verify exact retention boundary across all 64 retained slots */
    uint64_t oldest_retained = total_events - (uint64_t)ring_cap + 1ULL;
    CHECK(pd_read_event(arena, 1ULL, &ev) == PD_ERR_OVERFLOW);
    CHECK(pd_read_event(arena, oldest_retained / 2ULL, &ev) == PD_ERR_OVERFLOW);
    CHECK(pd_read_event(arena, oldest_retained - 1ULL, &ev) == PD_ERR_OVERFLOW);
    CHECK(pd_read_event(arena, total_events + 1ULL, &ev) == PD_ERR_NOENT);

    for (uint64_t seq = oldest_retained; seq <= total_events; seq++) {
        CHECK_OK(pd_read_event(arena, seq, &ev));
        CHECK(ev.seq == seq);
        CHECK(ev.lamport_ts >= seq);
    }

    pd_arena_stats_t st;
    CHECK_OK(pd_arena_stats(arena, &st));
    CHECK(st.total_events == total_events);
    CHECK(st.state_hash == shadow_hash);
    CHECK(st.active_slots == 0u);
    CHECK(st.data_used == 0ULL);
    CHECK(st.free_bytes == st.data_capacity);

    /* Trace export must fail with PD_ERR_OVERFLOW once ring has wrapped */
    CHECK(pd_trace_export(arena, trace_path) == PD_ERR_OVERFLOW);
    (void)unlink(trace_path);

    pd_verify_report_t rep;
    CHECK_OK(pd_trace_verify_arena(arena, &rep));
    CHECK(rep.event_count == (uint64_t)ring_cap);
    CHECK(rep.final_state_hash == shadow_hash);
    CHECK_OK(pd_arena_verify_heap(arena));

    pd_arena_close(arena);
    CHECK_OK(pd_arena_unlink(arena_path));
}

int main(void) {
    g_parent_pid = getpid();
    ensure_test_dir();
    CHECK(atexit(cleanup_test_dir_atexit) == 0);

    test_randomized_sigkill_mid_operation();
    test_pdtr_binary_mutation_fuzzer();
    test_4096_slot_exhaustion_and_checkerboard();
    test_generation_wraparound_and_reuse_stress();
    test_ring_wraparound_10000_events();

    CHECK(rmdir(g_test_dir) == 0);
    g_test_dir[0] = '\0';

    printf("ALL ADVERSARIAL C TESTS PASSED!\n");
    return 0;
}

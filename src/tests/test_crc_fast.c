#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "polydet_crc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

#define CHECK_OK(rc) do { \
    int32_t _rc = (rc); \
    if (_rc != PD_OK) { \
        fprintf(stderr, "FAIL [%s:%d]: %s returned %d\n", __FILE__, __LINE__, #rc, _rc); \
        exit(1); \
    } \
} while (0)

static uint32_t ref_crc32c_bitwise(const uint8_t* data, uint64_t len) {
    if (len == 0ULL || !data) {
        return 0u;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (uint64_t i = 0ULL; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static void fill_pattern(uint8_t* buf, size_t len, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < len; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = (uint8_t)(s >> 56);
    }
}

static double elapsed_sec(struct timespec t0, struct timespec t1) {
    return (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
}

static void test_known_vectors_and_exact_bounds(void) {
    printf("[test] known vectors & ASan exact-allocation bounds...\n");
    CHECK(pd_crc32c_fast("123456789", 9ULL) == 0xE3069283u);
    CHECK(pd_crc32c_fast("", 0ULL) == 0u);
    CHECK(pd_crc32c_fast(NULL, 0ULL) == 0u);
    CHECK(pd_crc32c_fast(NULL, 128ULL) == 0u);

    static const size_t edge_lens[] = {
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65,
        191, 192, 193, 199, 255, 256, 767, 768, 769,
        1023, 1024, 3071, 3072, 3073, 4095, 4096, 4097,
        24575, 24576, 24577
    };
    for (size_t i = 0; i < sizeof(edge_lens) / sizeof(edge_lens[0]); i++) {
        size_t n = edge_lens[i];
        uint8_t* exact = (n > 0) ? (uint8_t*)malloc(n) : NULL;
        if (n > 0) {
            CHECK(exact != NULL);
            fill_pattern(exact, n, 0xA5A50000ULL + (uint64_t)n);
        }
        uint32_t got = pd_crc32c_fast(exact, (uint64_t)n);
        uint32_t exp = ref_crc32c_bitwise(exact, (uint64_t)n);
        CHECK(got == exp);
        free(exact);
    }
}

static void test_lengths_and_alignments(void) {
    printf("[test] lengths 0..4096 x alignments 0..63 vs bitwise ref...\n");
    const size_t max_len = 4096u;
    const size_t max_align = 64u;
    uint8_t* raw = (uint8_t*)malloc(max_align + max_align + max_len);
    CHECK(raw != NULL);

    uintptr_t addr = (uintptr_t)raw;
    size_t base_pad = (max_align - (addr % max_align)) % max_align;
    uint8_t* aligned_base = raw + base_pad;
    fill_pattern(aligned_base, max_align + max_len, 0x13579BDF2468ACE0ULL);

    uint32_t* ref_prefix = (uint32_t*)malloc((max_len + 1u) * sizeof(uint32_t));
    CHECK(ref_prefix != NULL);

    for (size_t align = 0; align < max_align; align++) {
        const uint8_t* p = aligned_base + align;
        CHECK((((uintptr_t)p) & 63u) == align);

        uint32_t crc = 0xFFFFFFFFu;
        ref_prefix[0] = 0u;
        for (size_t i = 0; i < max_len; i++) {
            crc ^= p[i];
            for (int b = 0; b < 8; b++) {
                uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
                crc = (crc >> 1) ^ (0x82F63B78u & mask);
            }
            ref_prefix[i + 1u] = crc ^ 0xFFFFFFFFu;
        }

        for (size_t len = 0; len <= max_len; len++) {
            uint32_t got = pd_crc32c_fast(p, (uint64_t)len);
            if (got != ref_prefix[len]) {
                fprintf(stderr, "Mismatch align=%zu len=%zu: got=0x%08X exp=0x%08X\n",
                        align, len, got, ref_prefix[len]);
                exit(1);
            }
        }
    }

    free(ref_prefix);
    free(raw);
}

static void test_large_buffers(void) {
    printf("[test] 1 MiB & 16 MiB buffers vs bitwise ref...\n");
    const size_t len_1m = 1024u * 1024u;
    const size_t len_16m = 16u * 1024u * 1024u;
    uint8_t* buf = (uint8_t*)malloc(len_16m + 64u);
    CHECK(buf != NULL);
    fill_pattern(buf, len_16m + 64u, 0xCAFEBABE12345678ULL);

    CHECK(pd_crc32c_fast(buf, len_1m) == ref_crc32c_bitwise(buf, len_1m));
    CHECK(pd_crc32c_fast(buf + 13, len_1m - 13u) == ref_crc32c_bitwise(buf + 13, len_1m - 13u));
    CHECK(pd_crc32c_fast(buf, len_16m) == ref_crc32c_bitwise(buf, len_16m));
    CHECK(pd_crc32c_fast(buf + 37, len_16m - 19u) == ref_crc32c_bitwise(buf + 37, len_16m - 19u));

    free(buf);
}

static void test_page_crc_apis(void) {
    printf("[test] page CRC compute, update_range, verify & edge cases...\n");

    CHECK(pd_page_crc_count(0ULL) == 0ULL);
    CHECK(pd_page_crc_count(1ULL) == 1ULL);
    CHECK(pd_page_crc_count(PD_CRC_PAGE_SIZE - 1ULL) == 1ULL);
    CHECK(pd_page_crc_count(PD_CRC_PAGE_SIZE) == 1ULL);
    CHECK(pd_page_crc_count(PD_CRC_PAGE_SIZE + 1ULL) == 2ULL);
    CHECK(pd_page_crc_count(4ULL * 1024ULL * 1024ULL) == 1024ULL);
    CHECK(pd_page_crc_count(16ULL * 1024ULL * 1024ULL) == 4096ULL);
    CHECK(pd_page_crc_count(UINT64_MAX) == ((UINT64_MAX - 1ULL) / PD_CRC_PAGE_SIZE) + 1ULL);

    uint32_t root = 0xDEADBEEFu;
    uint64_t bad_page = 999ULL;
    CHECK_OK(pd_page_crc_compute(NULL, 0ULL, NULL, 0ULL, &root));
    CHECK(root == 0u);
    CHECK_OK(pd_page_crc_update_range(NULL, 0ULL, 0ULL, 0ULL, NULL, 0ULL, &root));
    CHECK(root == 0u);
    CHECK_OK(pd_page_crc_verify(NULL, 0ULL, NULL, 0ULL, &bad_page));
    CHECK(bad_page == 0ULL);

    uint32_t dummy_crcs[4] = {0};
    uint8_t dummy_data[16] = {0};
    CHECK(pd_page_crc_compute(NULL, 16ULL, dummy_crcs, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_compute(dummy_data, 16ULL, NULL, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_compute(dummy_data, 16ULL, dummy_crcs, 0ULL, &root) == PD_ERR_NOMEM);
    CHECK(pd_page_crc_compute(dummy_data, PD_CRC_PAGE_SIZE + 1ULL, dummy_crcs, 1ULL, &root) == PD_ERR_NOMEM);

    CHECK(pd_page_crc_update_range(NULL, 16ULL, 0ULL, 4ULL, dummy_crcs, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_update_range(dummy_data, 16ULL, 0ULL, 4ULL, NULL, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_update_range(NULL, 16ULL, 0ULL, 0ULL, dummy_crcs, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_update_range(dummy_data, 16ULL, 0ULL, 4ULL, dummy_crcs, 0ULL, &root) == PD_ERR_NOMEM);
    CHECK(pd_page_crc_update_range(dummy_data, 16ULL, UINT64_MAX - 5ULL, 10ULL, dummy_crcs, 4ULL, &root) == PD_ERR_OVERFLOW);
    CHECK(pd_page_crc_update_range(dummy_data, 16ULL, 17ULL, 0ULL, dummy_crcs, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_update_range(dummy_data, 16ULL, 12ULL, 5ULL, dummy_crcs, 4ULL, &root) == PD_ERR_INVALID);
    CHECK(pd_page_crc_update_range(dummy_data, 0ULL, 0ULL, 1ULL, dummy_crcs, 4ULL, &root) == PD_ERR_INVALID);

    CHECK(pd_page_crc_verify(NULL, 16ULL, dummy_crcs, 4ULL, &bad_page) == PD_ERR_INVALID);
    CHECK(pd_page_crc_verify(dummy_data, 16ULL, NULL, 4ULL, &bad_page) == PD_ERR_INVALID);
    CHECK(pd_page_crc_verify(dummy_data, 16ULL, dummy_crcs, 0ULL, &bad_page) == PD_ERR_NOMEM);

    /* 4 MiB buffer + non-page-aligned tail check */
    const size_t len_4m = 4u * 1024u * 1024u;
    const uint64_t pages_4m = pd_page_crc_count(len_4m);
    CHECK(pages_4m == 1024ULL);

    uint8_t* buf = (uint8_t*)malloc(len_4m + 123u);
    uint32_t* page_crcs = (uint32_t*)malloc(pages_4m * sizeof(uint32_t));
    uint32_t* ref_crcs = (uint32_t*)malloc(pages_4m * sizeof(uint32_t));
    CHECK(buf != NULL && page_crcs != NULL && ref_crcs != NULL);
    fill_pattern(buf, len_4m + 123u, 0x9988776655443322ULL);

    uint32_t root_inc = 0u;
    uint32_t root_ref = 0u;
    CHECK_OK(pd_page_crc_compute(buf, len_4m, page_crcs, pages_4m, &root_inc));
    CHECK(root_inc == pd_crc32c_fast(page_crcs, pages_4m * sizeof(uint32_t)));
    CHECK_OK(pd_page_crc_verify(buf, len_4m, page_crcs, pages_4m, &bad_page));

    /* Zero-length dirty range should preserve exact CRCs and root */
    CHECK_OK(pd_page_crc_update_range(buf, len_4m, len_4m, 0ULL, page_crcs, pages_4m, &root_ref));
    CHECK(root_ref == root_inc);

    /* Mutate 4 KiB aligned page (page 333) inside 4 MiB buffer */
    const uint64_t dirty_off_aligned = 333ULL * PD_CRC_PAGE_SIZE;
    for (size_t i = 0; i < PD_CRC_PAGE_SIZE; i++) {
        buf[dirty_off_aligned + i] ^= (uint8_t)((i * 17u + 5u) & 0xFFu);
    }
    /* Temporarily perturb page 0 in memory without marking it dirty to prove only page 333 is touched */
    buf[17] ^= 0xFFu;
    uint32_t saved_page0_crc = page_crcs[0];
    CHECK_OK(pd_page_crc_update_range(buf, len_4m, dirty_off_aligned, PD_CRC_PAGE_SIZE,
                                      page_crcs, pages_4m, &root_inc));
    CHECK(page_crcs[0] == saved_page0_crc);
    buf[17] ^= 0xFFu;

    CHECK_OK(pd_page_crc_compute(buf, len_4m, ref_crcs, pages_4m, &root_ref));
    CHECK(root_inc == root_ref);
    CHECK(memcmp(page_crcs, ref_crcs, pages_4m * sizeof(uint32_t)) == 0);
    CHECK_OK(pd_page_crc_verify(buf, len_4m, page_crcs, pages_4m, NULL));

    /* Unaligned 4 KiB mutation spanning pages 500 and 501 */
    const uint64_t dirty_off_span = 500ULL * PD_CRC_PAGE_SIZE + 4000ULL;
    for (size_t i = 0; i < PD_CRC_PAGE_SIZE; i++) {
        buf[dirty_off_span + i] = (uint8_t)(buf[dirty_off_span + i] + 13u);
    }
    CHECK_OK(pd_page_crc_update_range(buf, len_4m, dirty_off_span, PD_CRC_PAGE_SIZE,
                                      page_crcs, pages_4m, &root_inc));
    CHECK_OK(pd_page_crc_compute(buf, len_4m, ref_crcs, pages_4m, &root_ref));
    CHECK(root_inc == root_ref);
    CHECK(memcmp(page_crcs, ref_crcs, pages_4m * sizeof(uint32_t)) == 0);

    /* Single-bit flips detected at exact page index */
    static const uint64_t flip_offsets[] = {
        0ULL,
        PD_CRC_PAGE_SIZE - 1ULL,
        PD_CRC_PAGE_SIZE,
        512ULL * PD_CRC_PAGE_SIZE + 2048ULL,
        1023ULL * PD_CRC_PAGE_SIZE + 4095ULL
    };
    for (size_t i = 0; i < sizeof(flip_offsets) / sizeof(flip_offsets[0]); i++) {
        uint64_t off = flip_offsets[i];
        uint64_t exp_page = off / PD_CRC_PAGE_SIZE;
        buf[off] ^= 0x01u;
        bad_page = UINT64_MAX;
        CHECK(pd_page_crc_verify(buf, len_4m, page_crcs, pages_4m, &bad_page) == PD_ERR_CORRUPT);
        CHECK(bad_page == exp_page);
        buf[off] ^= 0x01u;
        CHECK_OK(pd_page_crc_verify(buf, len_4m, page_crcs, pages_4m, &bad_page));
    }

    /* Two flipped bits must report the earlier page index */
    buf[700ULL * PD_CRC_PAGE_SIZE + 10ULL] ^= 0x80u;
    buf[200ULL * PD_CRC_PAGE_SIZE + 10ULL] ^= 0x04u;
    CHECK(pd_page_crc_verify(buf, len_4m, page_crcs, pages_4m, &bad_page) == PD_ERR_CORRUPT);
    CHECK(bad_page == 200ULL);
    buf[700ULL * PD_CRC_PAGE_SIZE + 10ULL] ^= 0x80u;
    buf[200ULL * PD_CRC_PAGE_SIZE + 10ULL] ^= 0x04u;

    /* Non-page-aligned total length (4 MiB + 123) partial last page */
    const size_t len_odd = len_4m + 123u;
    const uint64_t pages_odd = pd_page_crc_count(len_odd);
    CHECK(pages_odd == 1025ULL);
    uint32_t* odd_crcs = (uint32_t*)malloc(pages_odd * sizeof(uint32_t));
    uint32_t* odd_ref = (uint32_t*)malloc(pages_odd * sizeof(uint32_t));
    CHECK(odd_crcs != NULL && odd_ref != NULL);
    CHECK_OK(pd_page_crc_compute(buf, len_odd, odd_crcs, pages_odd, &root_inc));
    buf[len_odd - 1u] ^= 0x40u;
    CHECK(pd_page_crc_verify(buf, len_odd, odd_crcs, pages_odd, &bad_page) == PD_ERR_CORRUPT);
    CHECK(bad_page == 1024ULL);
    CHECK_OK(pd_page_crc_update_range(buf, len_odd, len_odd - 1u, 1ULL,
                                      odd_crcs, pages_odd, &root_inc));
    CHECK_OK(pd_page_crc_compute(buf, len_odd, odd_ref, pages_odd, &root_ref));
    CHECK(root_inc == root_ref);
    CHECK(memcmp(odd_crcs, odd_ref, pages_odd * sizeof(uint32_t)) == 0);
    CHECK_OK(pd_page_crc_verify(buf, len_odd, odd_crcs, pages_odd, &bad_page));

    free(odd_ref);
    free(odd_crcs);
    free(ref_crcs);
    free(page_crcs);
    free(buf);
}

static void benchmark_16mib(void) {
    printf("[bench] 16 MiB throughput: pd_crc32c_fast vs 4 KiB pd_page_crc_update_range...\n");
    const size_t len_16m = 16u * 1024u * 1024u;
    const uint64_t pages_16m = pd_page_crc_count(len_16m);
    uint8_t* buf = (uint8_t*)malloc(len_16m);
    uint32_t* page_crcs = (uint32_t*)malloc(pages_16m * sizeof(uint32_t));
    CHECK(buf != NULL && page_crcs != NULL);
    fill_pattern(buf, len_16m, 0x0F1E2D3C4B5A6978ULL);

    uint32_t root_crc = 0u;
    CHECK_OK(pd_page_crc_compute(buf, len_16m, page_crcs, pages_16m, &root_crc));

    volatile uint32_t sink = 0u;
    /* Warmup */
    for (int i = 0; i < 4; i++) {
        sink ^= pd_crc32c_fast(buf, len_16m);
    }

    const int full_iters = 64;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < full_iters; i++) {
        sink ^= pd_crc32c_fast(buf, len_16m);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double full_sec = elapsed_sec(t0, t1);
    double full_mib_s = ((double)full_iters * 16.0) / full_sec;
    double full_us = (full_sec / (double)full_iters) * 1e6;

    /* Benchmark 4 KiB incremental pd_page_crc_update_range inside 16 MiB buffer */
    for (int i = 0; i < 1000; i++) {
        uint64_t off = ((uint64_t)(i & 4095)) * PD_CRC_PAGE_SIZE;
        buf[off] ^= 1u;
        CHECK_OK(pd_page_crc_update_range(buf, len_16m, off, PD_CRC_PAGE_SIZE,
                                          page_crcs, pages_16m, &root_crc));
        sink ^= root_crc;
    }

    const int inc_iters = 100000;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < inc_iters; i++) {
        uint64_t off = ((uint64_t)(i & 4095)) * PD_CRC_PAGE_SIZE;
        buf[off] ^= 1u;
        (void)pd_page_crc_update_range(buf, len_16m, off, PD_CRC_PAGE_SIZE,
                                       page_crcs, pages_16m, &root_crc);
        sink ^= root_crc;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double inc_sec = elapsed_sec(t0, t1);
    double inc_us = (inc_sec / (double)inc_iters) * 1e6;
    double inc_dirty_mib_s = ((double)inc_iters * (4096.0 / (1024.0 * 1024.0))) / inc_sec;
    double inc_eff_16m_mib_s = ((double)inc_iters * 16.0) / inc_sec;
    double speedup = full_us / inc_us;

    printf("  pd_crc32c_fast (16 MiB):                  %.2f MiB/s (%.2f us/call, %d iters)\n",
           full_mib_s, full_us, full_iters);
    printf("  pd_page_crc_update_range (4 KiB / 16 MiB): %.2f MiB/s effective 16 MiB state (%.2f MiB/s dirty-bytes, %.3f us/call, %d iters, %.1fx speedup)\n",
           inc_eff_16m_mib_s, inc_dirty_mib_s, inc_us, inc_iters, speedup);
    (void)sink;

    free(page_crcs);
    free(buf);
}

int main(void) {
    test_known_vectors_and_exact_bounds();
    test_lengths_and_alignments();
    test_large_buffers();
    test_page_crc_apis();
    benchmark_16mib();
    printf("ALL CRC_FAST TESTS PASSED\n");
    return 0;
}

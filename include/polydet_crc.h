#ifndef POLYDET_CRC_H
#define POLYDET_CRC_H

#include "polydet.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PD_CRC_PAGE_SIZE 4096ULL

/*
 * Fast Castagnoli CRC32C (0x82F63B78 reflected) with runtime CPUID dispatch.
 * Uses 3-lane parallel SSE4.2 + PCLMULQDQ when supported, single-lane SSE4.2
 * for small buffers or CPUs without PCLMULQDQ, and slicing-by-8 C11 fallback.
 * Returns 0 when data is NULL or len == 0.
 */
PD_API uint32_t pd_crc32c_fast(const void* data, uint64_t len);

/*
 * Returns the number of PD_CRC_PAGE_SIZE pages required to cover len bytes
 * (0 when len == 0). Overflow-safe for all uint64_t values.
 */
PD_API uint64_t pd_page_crc_count(uint64_t len);

/*
 * Computes page-granular CRC32C values for [0, len) into out_page_crcs and
 * hashes the resulting out_page_crcs array into *out_root_crc (if non-NULL).
 * Returns PD_OK or a negative pd_status_t code.
 */
PD_API int32_t pd_page_crc_compute(
    const void* data,
    uint64_t len,
    uint32_t* out_page_crcs,
    uint64_t max_pages,
    uint32_t* out_root_crc
);

/*
 * Incrementally recomputes page CRCs ONLY for pages intersecting
 * [dirty_off, dirty_off + dirty_len), then updates *out_root_crc (if non-NULL)
 * by hashing the page_crcs array via pd_crc32c_fast.
 * Returns PD_OK or a negative pd_status_t code on NULL/overflow/bounds error.
 */
PD_API int32_t pd_page_crc_update_range(
    const void* data,
    uint64_t len,
    uint64_t dirty_off,
    uint64_t dirty_len,
    uint32_t* page_crcs,
    uint64_t max_pages,
    uint32_t* out_root_crc
);

/*
 * Verifies [0, len) page-by-page against expected_page_crcs.
 * On mismatch, sets *out_first_bad_page (if non-NULL) to the first differing
 * page index and returns PD_ERR_CORRUPT. Returns PD_OK when all pages match.
 */
PD_API int32_t pd_page_crc_verify(
    const void* data,
    uint64_t len,
    const uint32_t* expected_page_crcs,
    uint64_t max_pages,
    uint64_t* out_first_bad_page
);

#ifdef __cplusplus
}
#endif

#endif /* POLYDET_CRC_H */

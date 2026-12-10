#ifndef POLYDET_NOTIFY_H
#define POLYDET_NOTIFY_H

#include "polydet.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PD_FAST_RING_MAGIC   0x50444652u /* "PDFR" */
#define PD_FAST_RING_MIN_CAP 16u

/*
 * Compact 24-byte fast-path message for the lock-free SPSC ring.
 */
typedef struct pd_fast_msg {
    uint32_t slot_id;
    uint32_t generation;
    uint64_t seq;
    uint64_t meta;
} pd_fast_msg_t;

/*
 * Cache-line aligned lock-free SPSC ring in shared or process-local memory.
 *
 * Layout:
 *   Line 0 (0..63):    immutable ring metadata (magic, abi_version, capacity, mask, ring_bytes)
 *   Line 1 (64..127):  producer-owned atomic head cursor
 *   Line 2 (128..191): consumer-owned atomic tail cursor
 *   Line 3 (192..255): coalesced wakeup flag (wait_pending)
 *   Line 4+ (256..):   capacity * pd_fast_msg_t slots
 */
typedef struct pd_fast_ring {
    _Alignas(64) uint32_t magic;
    uint32_t abi_version;
    uint32_t capacity;
    uint32_t mask;
    uint64_t ring_bytes;
    uint8_t  _pad0[40];

    _Alignas(64) _Atomic uint64_t head;
    uint8_t  _pad1[64 - sizeof(_Atomic uint64_t)];

    _Alignas(64) _Atomic uint64_t tail;
    uint8_t  _pad2[64 - sizeof(_Atomic uint64_t)];

    _Alignas(64) _Atomic uint32_t wait_pending;
    uint8_t  _pad3[64 - sizeof(_Atomic uint32_t)];

    _Alignas(64) pd_fast_msg_t slots[];
} pd_fast_ring_t;

typedef struct pd_notifier pd_notifier_t;

/*
 * Compute required shared-memory byte size for a ring of `capacity` messages.
 * `capacity` must be a power of 2 >= PD_FAST_RING_MIN_CAP (16).
 * Returns 0 if `capacity` is invalid or overflows uint64_t.
 */
PD_API uint64_t pd_fast_ring_bytes(uint32_t capacity);

/*
 * Initialize a fast SPSC ring in caller-provided 64-byte aligned memory `mem`
 * of at least `pd_fast_ring_bytes(capacity)` bytes.
 * Returns NULL (setting errno) on invalid arguments or insufficient/unaligned memory.
 */
PD_API pd_fast_ring_t* pd_fast_ring_init(void* mem, uint64_t bytes, uint32_t capacity);

/*
 * Validate and attach to an already-initialized fast SPSC ring in `mem`.
 * Returns NULL (setting errno) if `mem` is NULL, misaligned, truncated, or corrupt.
 */
PD_API pd_fast_ring_t* pd_fast_ring_attach(void* mem, uint64_t bytes);

/*
 * Lock-free SPSC push (producer thread/process only).
 * Returns PD_OK, PD_ERR_OVERFLOW (full), PD_ERR_INVALID, or PD_ERR_CORRUPT.
 */
PD_API int32_t pd_fast_ring_push(pd_fast_ring_t* ring, const pd_fast_msg_t* msg);

/*
 * Lock-free SPSC pop (consumer thread/process only).
 * Returns PD_OK, PD_ERR_EMPTY (empty), PD_ERR_INVALID, or PD_ERR_CORRUPT.
 */
PD_API int32_t pd_fast_ring_pop(pd_fast_ring_t* ring, pd_fast_msg_t* out_msg);

/*
 * Create a new non-blocking Linux eventfd notifier (EFD_NONBLOCK | EFD_CLOEXEC).
 * Returns NULL (setting errno) on failure.
 */
PD_API pd_notifier_t* pd_notifier_create(void);

/*
 * Wrap an existing eventfd descriptor without taking ownership of `fd`.
 * Ensures O_NONBLOCK is enabled on `fd`. pd_notifier_close() does NOT close `fd`.
 * Returns NULL (setting errno) if `fd` is invalid or fcntl fails.
 */
PD_API pd_notifier_t* pd_notifier_from_fd(int fd);

/*
 * Return the underlying eventfd descriptor, or -1 if `notifier` is NULL.
 */
PD_API int pd_notifier_fd(const pd_notifier_t* notifier);

/*
 * Coalesced wakeup: pairs with pd_notifier_wait() via seq_cst Dekker ordering.
 * Atomically exchanges `ring->wait_pending` to 0 and writes to eventfd only if
 * a consumer was waiting, avoiding redundant syscalls during producer bursts.
 * Returns PD_OK, PD_ERR_INVALID, PD_ERR_CORRUPT, or PD_ERR_IO.
 */
PD_API int32_t pd_notifier_wake(pd_notifier_t* notifier, pd_fast_ring_t* ring);

/*
 * Wait until `ring` becomes non-empty or `timeout_ms` expires.
 * `timeout_ms == -1` waits indefinitely; `timeout_ms == 0` checks non-blocking;
 * `timeout_ms < -1` returns PD_ERR_INVALID.
 * Sets `ring->wait_pending = 1` with a seq_cst barrier before re-checking the ring,
 * then sleeps via poll() and drains the eventfd on wake.
 * Returns PD_OK when ring has data, PD_ERR_EMPTY on timeout, or PD_ERR_INVALID/CORRUPT/IO.
 */
PD_API int32_t pd_notifier_wait(pd_notifier_t* notifier, pd_fast_ring_t* ring, int timeout_ms);

/*
 * Close and free `notifier`. Safe on NULL. Closes the fd only if created by
 * pd_notifier_create().
 */
PD_API void pd_notifier_close(pd_notifier_t* notifier);

#ifdef __cplusplus
}
#endif

#endif /* POLYDET_NOTIFY_H */

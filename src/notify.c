#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../include/polydet_notify.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

_Static_assert(sizeof(pd_fast_msg_t) == 24, "pd_fast_msg_t must be 24 bytes");
_Static_assert(sizeof(pd_fast_ring_t) == 256, "pd_fast_ring_t header must be 256 bytes");
_Static_assert(_Alignof(pd_fast_ring_t) == 64, "pd_fast_ring_t must be 64-byte aligned");
_Static_assert(offsetof(pd_fast_ring_t, head) == 64, "head must start on cache line 1");
_Static_assert(offsetof(pd_fast_ring_t, tail) == 128, "tail must start on cache line 2");
_Static_assert(offsetof(pd_fast_ring_t, wait_pending) == 192, "wait_pending must start on cache line 3");
_Static_assert(offsetof(pd_fast_ring_t, slots) == 256, "slots must start on cache line 4");
_Static_assert(ATOMIC_LLONG_LOCK_FREE == 2, "64-bit atomics must be lock-free");
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "32-bit atomics must be lock-free");

struct pd_notifier {
    int  fd;
    bool owns_fd;
};

static inline bool pd_is_aligned64(const void* ptr) {
    return (((uintptr_t)ptr & 63u) == 0u);
}

static inline bool pd_is_valid_cap(uint32_t capacity) {
    return capacity >= PD_FAST_RING_MIN_CAP && (capacity & (capacity - 1u)) == 0u;
}

static int32_t pd_validate_ring_hdr(const pd_fast_ring_t* ring) {
    if (ring->magic != PD_FAST_RING_MAGIC || ring->abi_version != PD_ABI_VERSION) {
        return PD_ERR_CORRUPT;
    }
    if (!pd_is_valid_cap(ring->capacity) || ring->mask != (ring->capacity - 1u)) {
        return PD_ERR_CORRUPT;
    }
    uint64_t expected_bytes = pd_fast_ring_bytes(ring->capacity);
    if (expected_bytes == 0ULL || ring->ring_bytes != expected_bytes) {
        return PD_ERR_CORRUPT;
    }
    return PD_OK;
}

static int32_t pd_ring_has_data(pd_fast_ring_t* ring) {
    int32_t vrc = pd_validate_ring_hdr(ring);
    if (vrc != PD_OK) {
        return vrc;
    }
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_relaxed);
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    uint64_t used = head - tail;
    if (used > (uint64_t)ring->capacity) {
        return PD_ERR_CORRUPT;
    }
    return (used > 0ULL) ? PD_OK : PD_ERR_EMPTY;
}

static int pd_monotonic_now_ns(uint64_t* out_ns) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return -1;
    }
    *out_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    return 0;
}

static int32_t pd_drain_eventfd(int fd) {
    uint64_t val = 0ULL;
    for (;;) {
        ssize_t n = read(fd, &val, sizeof(val));
        if (n == (ssize_t)sizeof(val)) {
            return PD_OK;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return PD_OK;
        }
        return PD_ERR_IO;
    }
}

uint64_t pd_fast_ring_bytes(uint32_t capacity) {
    if (!pd_is_valid_cap(capacity)) {
        return 0ULL;
    }
    uint64_t hdr_bytes = (uint64_t)sizeof(pd_fast_ring_t);
    uint64_t slot_bytes = (uint64_t)sizeof(pd_fast_msg_t);
    if ((uint64_t)capacity > (UINT64_MAX - hdr_bytes) / slot_bytes) {
        return 0ULL;
    }
    return hdr_bytes + (uint64_t)capacity * slot_bytes;
}

pd_fast_ring_t* pd_fast_ring_init(void* mem, uint64_t bytes, uint32_t capacity) {
    if (!mem || !pd_is_aligned64(mem)) {
        errno = EINVAL;
        return NULL;
    }
    uint64_t req = pd_fast_ring_bytes(capacity);
    if (req == 0ULL || bytes < req || req > (uint64_t)SIZE_MAX) {
        errno = EINVAL;
        return NULL;
    }

    memset(mem, 0, (size_t)req);

    pd_fast_ring_t* ring = (pd_fast_ring_t*)mem;
    ring->magic = PD_FAST_RING_MAGIC;
    ring->abi_version = PD_ABI_VERSION;
    ring->capacity = capacity;
    ring->mask = capacity - 1u;
    ring->ring_bytes = req;
    atomic_init(&ring->head, 0ULL);
    atomic_init(&ring->tail, 0ULL);
    atomic_init(&ring->wait_pending, 0u);

    atomic_thread_fence(memory_order_release);
    return ring;
}

pd_fast_ring_t* pd_fast_ring_attach(void* mem, uint64_t bytes) {
    if (!mem || !pd_is_aligned64(mem) || bytes < (uint64_t)sizeof(pd_fast_ring_t)) {
        errno = EINVAL;
        return NULL;
    }

    pd_fast_ring_t* ring = (pd_fast_ring_t*)mem;
    if (pd_validate_ring_hdr(ring) != PD_OK || bytes < ring->ring_bytes) {
        errno = EPROTO;
        return NULL;
    }
    return ring;
}

int32_t pd_fast_ring_push(pd_fast_ring_t* ring, const pd_fast_msg_t* msg) {
    if (!ring || !msg || !pd_is_aligned64(ring)) {
        return PD_ERR_INVALID;
    }
    int32_t vrc = pd_validate_ring_hdr(ring);
    if (vrc != PD_OK) {
        return vrc;
    }

    uint64_t head = atomic_load_explicit(&ring->head, memory_order_relaxed);
    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_acquire);
    uint64_t used = head - tail;
    if (used > (uint64_t)ring->capacity) {
        return PD_ERR_CORRUPT;
    }
    if (used == (uint64_t)ring->capacity) {
        return PD_ERR_OVERFLOW;
    }

    ring->slots[head & (uint64_t)ring->mask] = *msg;
    atomic_store_explicit(&ring->head, head + 1ULL, memory_order_release);
    return PD_OK;
}

int32_t pd_fast_ring_pop(pd_fast_ring_t* ring, pd_fast_msg_t* out_msg) {
    if (!ring || !out_msg || !pd_is_aligned64(ring)) {
        return PD_ERR_INVALID;
    }
    int32_t vrc = pd_validate_ring_hdr(ring);
    if (vrc != PD_OK) {
        return vrc;
    }

    uint64_t tail = atomic_load_explicit(&ring->tail, memory_order_relaxed);
    uint64_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    uint64_t used = head - tail;
    if (used > (uint64_t)ring->capacity) {
        return PD_ERR_CORRUPT;
    }
    if (used == 0ULL) {
        return PD_ERR_EMPTY;
    }

    *out_msg = ring->slots[tail & (uint64_t)ring->mask];
    atomic_store_explicit(&ring->tail, tail + 1ULL, memory_order_release);
    return PD_OK;
}

pd_notifier_t* pd_notifier_create(void) {
    int fd = eventfd(0u, EFD_NONBLOCK | EFD_CLOEXEC);
    if (fd < 0) {
        return NULL;
    }
    pd_notifier_t* notifier = (pd_notifier_t*)calloc(1u, sizeof(*notifier));
    if (!notifier) {
        int saved_errno = errno;
        (void)close(fd);
        errno = saved_errno;
        return NULL;
    }
    notifier->fd = fd;
    notifier->owns_fd = true;
    return notifier;
}

pd_notifier_t* pd_notifier_from_fd(int fd) {
    if (fd < 0) {
        errno = EBADF;
        return NULL;
    }
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0) {
        return NULL;
    }
    if ((flags & O_NONBLOCK) == 0) {
        if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
            return NULL;
        }
    }

    pd_notifier_t* notifier = (pd_notifier_t*)calloc(1u, sizeof(*notifier));
    if (!notifier) {
        return NULL;
    }
    notifier->fd = fd;
    notifier->owns_fd = false;
    return notifier;
}

int pd_notifier_fd(const pd_notifier_t* notifier) {
    if (!notifier) {
        return -1;
    }
    return notifier->fd;
}

int32_t pd_notifier_wake(pd_notifier_t* notifier, pd_fast_ring_t* ring) {
    if (!notifier || !ring || notifier->fd < 0 || !pd_is_aligned64(ring)) {
        return PD_ERR_INVALID;
    }
    int32_t vrc = pd_validate_ring_hdr(ring);
    if (vrc != PD_OK) {
        return vrc;
    }

    /*
     * Dekker barrier pairing with pd_notifier_wait():
     * Producer's release store to ring->head precedes this seq_cst fence,
     * ensuring either consumer sees the updated head or we observe wait_pending == 1.
     */
    atomic_thread_fence(memory_order_seq_cst);
    uint32_t was_waiting = atomic_exchange_explicit(
        &ring->wait_pending, 0u, memory_order_seq_cst);
    if (was_waiting == 0u) {
        return PD_OK;
    }

    uint64_t val = 1ULL;
    for (;;) {
        ssize_t n = write(notifier->fd, &val, sizeof(val));
        if (n == (ssize_t)sizeof(val)) {
            return PD_OK;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            /* Counter saturated; descriptor is already POLLIN-ready. */
            return PD_OK;
        }
        return PD_ERR_IO;
    }
}

int32_t pd_notifier_wait(pd_notifier_t* notifier, pd_fast_ring_t* ring, int timeout_ms) {
    if (!notifier || !ring || notifier->fd < 0 || !pd_is_aligned64(ring) || timeout_ms < -1) {
        return PD_ERR_INVALID;
    }

    int32_t chk = pd_ring_has_data(ring);
    if (chk != PD_ERR_EMPTY) {
        return chk;
    }
    if (timeout_ms == 0) {
        return PD_ERR_EMPTY;
    }

    uint64_t deadline_ns = 0ULL;
    if (timeout_ms > 0) {
        uint64_t now_ns = 0ULL;
        if (pd_monotonic_now_ns(&now_ns) != 0) {
            return PD_ERR_IO;
        }
        deadline_ns = now_ns + (uint64_t)timeout_ms * 1000000ULL;
    }

    for (;;) {
        /*
         * Dekker barrier pairing with pd_notifier_wake():
         * Publish wait_pending = 1 and enforce seq_cst ordering BEFORE
         * re-checking ring->head so no push+wake can slip past unseen.
         */
        atomic_store_explicit(&ring->wait_pending, 1u, memory_order_seq_cst);
        atomic_thread_fence(memory_order_seq_cst);

        chk = pd_ring_has_data(ring);
        if (chk != PD_ERR_EMPTY) {
            atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
            return chk;
        }

        int poll_ms = -1;
        if (timeout_ms > 0) {
            uint64_t now_ns = 0ULL;
            if (pd_monotonic_now_ns(&now_ns) != 0) {
                atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
                return PD_ERR_IO;
            }
            if (now_ns >= deadline_ns) {
                atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
                return pd_ring_has_data(ring);
            }
            uint64_t rem_ns = deadline_ns - now_ns;
            uint64_t rem_ms = (rem_ns + 999999ULL) / 1000000ULL;
            poll_ms = (rem_ms > (uint64_t)INT_MAX) ? INT_MAX : (int)rem_ms;
        }

        struct pollfd pfd;
        pfd.fd = notifier->fd;
        pfd.events = POLLIN;
        pfd.revents = 0;

        int prc = poll(&pfd, 1u, poll_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
            return PD_ERR_IO;
        }
        if (prc == 0) {
            atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
            return pd_ring_has_data(ring);
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
            return PD_ERR_IO;
        }
        if ((pfd.revents & POLLIN) != 0) {
            int32_t drc = pd_drain_eventfd(notifier->fd);
            if (drc != PD_OK) {
                atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
                return drc;
            }
            chk = pd_ring_has_data(ring);
            if (chk != PD_ERR_EMPTY) {
                atomic_store_explicit(&ring->wait_pending, 0u, memory_order_relaxed);
                return chk;
            }
        }
    }
}

void pd_notifier_close(pd_notifier_t* notifier) {
    if (!notifier) {
        return;
    }
    if (notifier->owns_fd && notifier->fd >= 0) {
        (void)close(notifier->fd);
    }
    notifier->fd = -1;
    free(notifier);
}

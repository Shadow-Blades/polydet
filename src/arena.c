#include "polydet_internal.h"

#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int32_t pd_errno_to_status(int err) {
    switch (err) {
        case ENOENT:
            return PD_ERR_NOENT;
        case EEXIST:
            return PD_ERR_EXISTS;
        case ENOMEM:
        case ENOSPC:
            return PD_ERR_NOMEM;
        case EINVAL:
            return PD_ERR_INVALID;
        case EBUSY:
            return PD_ERR_BUSY;
        default:
            return PD_ERR_IO;
    }
}

static int32_t pd_resolve_name(const char* name, bool* out_is_shm, const char** out_path) {
    if (!name || name[0] == '\0') {
        return PD_ERR_INVALID;
    }
    if (strncmp(name, "shm:", 4) == 0) {
        const char* rest = name + 4;
        if (rest[0] == '\0') {
            return PD_ERR_INVALID;
        }
        *out_is_shm = true;
        *out_path = rest;
        return PD_OK;
    }
    if (name[0] == '/') {
        if (name[1] == '\0') {
            return PD_ERR_INVALID;
        }
        if (strchr(name + 1, '/') == NULL) {
            *out_is_shm = true;
            *out_path = name;
            return PD_OK;
        }
    }
    *out_is_shm = false;
    *out_path = name;
    return PD_OK;
}

static int pd_open_backing(const char* path, bool is_shm, int oflag, mode_t mode) {
    if (is_shm) {
        return shm_open(path, oflag, mode);
    }
    return open(path, oflag, mode);
}

static int pd_unlink_backing(const char* path, bool is_shm) {
    if (is_shm) {
        return shm_unlink(path);
    }
    return unlink(path);
}

static inline pd_heap_block_t* pd_heap_block_at(uint8_t* data_base, uint64_t rel_off) {
    return (pd_heap_block_t*)(void*)(data_base + rel_off);
}

static inline bool pd_heap_is_free(const pd_heap_block_t* blk) {
    return (blk->flags & PD_BLOCK_FLAG_FREE) != 0;
}

static int32_t pd_dtype_elem_size(uint32_t dtype, int64_t* out_elem_size) {
    switch ((pd_dtype_t)dtype) {
        case PD_DTYPE_BYTES:
        case PD_DTYPE_UINT8:
            *out_elem_size = 1;
            return PD_OK;
        case PD_DTYPE_INT32:
        case PD_DTYPE_FLOAT32:
            *out_elem_size = 4;
            return PD_OK;
        case PD_DTYPE_INT64:
        case PD_DTYPE_FLOAT64:
            *out_elem_size = 8;
            return PD_OK;
        default:
            return PD_ERR_INVALID;
    }
}

int32_t pd_lock(pd_arena_t* arena) {
    if (!arena || !arena->hdr) {
        return PD_ERR_INVALID;
    }
    int rc = pthread_mutex_lock(&arena->hdr->lock);
    if (rc == 0) {
        return PD_OK;
    }
    if (rc == EOWNERDEAD) {
        if (pd_verify_heap_locked(arena) != PD_OK) {
            /* Unlock without marking consistent -> transitions mutex to ENOTRECOVERABLE */
            (void)pthread_mutex_unlock(&arena->hdr->lock);
            return PD_ERR_CORRUPT;
        }
        if (pthread_mutex_consistent(&arena->hdr->lock) != 0) {
            (void)pthread_mutex_unlock(&arena->hdr->lock);
            return PD_ERR_CORRUPT;
        }
        return PD_OK;
    }
    if (rc == ENOTRECOVERABLE) {
        return PD_ERR_CORRUPT;
    }
    return PD_ERR_IO;
}

int32_t pd_arena_validate_hdr(const pd_arena_t* arena) {
    if (!arena || !arena->hdr || !arena->base) {
        return PD_ERR_INVALID;
    }
    atomic_thread_fence(memory_order_acquire);
    const pd_arena_header_t* hdr = arena->hdr;
    if (hdr->magic != PD_MAGIC || hdr->abi_version != PD_ABI_VERSION || hdr->initialized != 1u) {
        return PD_ERR_CORRUPT;
    }
    if (hdr->total_slots != PD_MAX_SLOTS) {
        return PD_ERR_CORRUPT;
    }
    if (hdr->ring_capacity < PD_MIN_RING_CAP ||
        (hdr->ring_capacity & (hdr->ring_capacity - 1u)) != 0u) {
        return PD_ERR_CORRUPT;
    }
    if (hdr->arena_bytes < sizeof(pd_arena_header_t) || hdr->arena_bytes > arena->mapped_bytes) {
        return PD_ERR_CORRUPT;
    }

    uint64_t slots_bytes = (uint64_t)PD_MAX_SLOTS * sizeof(pd_buf_desc_t);
    if (hdr->slots_offset < sizeof(pd_arena_header_t) ||
        (hdr->slots_offset % PD_HEAP_ALIGN) != 0 ||
        hdr->slots_offset > hdr->arena_bytes ||
        slots_bytes > hdr->arena_bytes - hdr->slots_offset) {
        return PD_ERR_CORRUPT;
    }

    uint64_t ring_bytes = (uint64_t)hdr->ring_capacity * sizeof(pd_event_t);
    if (hdr->ring_offset < hdr->slots_offset + slots_bytes ||
        (hdr->ring_offset % 16ULL) != 0 ||
        hdr->ring_offset > hdr->arena_bytes ||
        ring_bytes > hdr->arena_bytes - hdr->ring_offset) {
        return PD_ERR_CORRUPT;
    }

    if (hdr->data_offset < hdr->ring_offset + ring_bytes ||
        (hdr->data_offset % PD_HEAP_ALIGN) != 0 ||
        hdr->data_capacity < PD_MIN_HEAP_BYTES ||
        (hdr->data_capacity % PD_HEAP_ALIGN) != 0 ||
        hdr->data_offset > hdr->arena_bytes ||
        hdr->data_capacity > hdr->arena_bytes - hdr->data_offset) {
        return PD_ERR_CORRUPT;
    }
    return PD_OK;
}

static int32_t pd_heap_alloc_locked(
    pd_arena_t* arena,
    uint32_t slot_id,
    uint64_t req_size,
    uint64_t* out_arena_payload_off
) {
    pd_arena_header_t* hdr = arena->hdr;
    uint8_t* data_base = arena->base + hdr->data_offset;

    if (req_size == 0 || req_size > hdr->data_capacity - sizeof(pd_heap_block_t)) {
        return PD_ERR_NOMEM;
    }

    uint64_t aligned_payload = PD_ALIGN_UP(req_size, PD_HEAP_ALIGN);
    if (aligned_payload < PD_HEAP_ALIGN) {
        aligned_payload = PD_HEAP_ALIGN;
    }
    if (aligned_payload > hdr->data_capacity - sizeof(pd_heap_block_t)) {
        return PD_ERR_NOMEM;
    }
    uint64_t needed = sizeof(pd_heap_block_t) + aligned_payload;

    uint64_t rel_off = 0;
    uint64_t max_steps = hdr->data_capacity / (sizeof(pd_heap_block_t) + PD_HEAP_ALIGN) + 1ULL;
    uint64_t steps = 0;

    while (rel_off < hdr->data_capacity) {
        if (++steps > max_steps || (rel_off % PD_HEAP_ALIGN) != 0 ||
            rel_off + sizeof(pd_heap_block_t) > hdr->data_capacity) {
            return PD_ERR_CORRUPT;
        }
        pd_heap_block_t* blk = pd_heap_block_at(data_base, rel_off);
        if (blk->magic != PD_BLOCK_MAGIC ||
            blk->block_size < sizeof(pd_heap_block_t) + PD_HEAP_ALIGN ||
            (blk->block_size % PD_HEAP_ALIGN) != 0 ||
            rel_off + blk->block_size > hdr->data_capacity) {
            return PD_ERR_CORRUPT;
        }

        if (pd_heap_is_free(blk) && blk->block_size >= needed) {
            uint64_t rem = blk->block_size - needed;
            if (rem >= sizeof(pd_heap_block_t) + PD_HEAP_ALIGN) {
                uint64_t next_rel = rel_off + needed;
                pd_heap_block_t* rem_blk = pd_heap_block_at(data_base, next_rel);
                memset(rem_blk, 0, sizeof(*rem_blk));
                rem_blk->magic = PD_BLOCK_MAGIC;
                rem_blk->flags = PD_BLOCK_FLAG_FREE;
                rem_blk->block_size = rem;
                rem_blk->prev_size = needed;
                rem_blk->slot_id = UINT64_MAX;
                rem_blk->req_size = 0;

                if (next_rel + rem < hdr->data_capacity) {
                    pd_heap_block_t* after = pd_heap_block_at(data_base, next_rel + rem);
                    if (after->magic != PD_BLOCK_MAGIC) {
                        return PD_ERR_CORRUPT;
                    }
                    after->prev_size = rem;
                }
                blk->block_size = needed;
            }

            blk->flags = 0u;
            blk->slot_id = (uint64_t)slot_id;
            blk->req_size = req_size;

            hdr->data_used += blk->block_size;
            hdr->free_bytes -= blk->block_size;
            *out_arena_payload_off = hdr->data_offset + rel_off + sizeof(pd_heap_block_t);
            return PD_OK;
        }

        rel_off += blk->block_size;
    }

    return (rel_off == hdr->data_capacity) ? PD_ERR_NOMEM : PD_ERR_CORRUPT;
}

static int32_t pd_heap_can_free_locked(
    const pd_arena_t* arena,
    uint64_t payload_arena_off,
    uint32_t expected_slot_id
) {
    const pd_arena_header_t* hdr = arena->hdr;
    const uint8_t* data_base = arena->base + hdr->data_offset;

    if (payload_arena_off < hdr->data_offset + sizeof(pd_heap_block_t) ||
        payload_arena_off >= hdr->data_offset + hdr->data_capacity) {
        return PD_ERR_CORRUPT;
    }

    uint64_t rel_off = payload_arena_off - hdr->data_offset - sizeof(pd_heap_block_t);
    if ((rel_off % PD_HEAP_ALIGN) != 0) {
        return PD_ERR_CORRUPT;
    }

    const pd_heap_block_t* blk = (const pd_heap_block_t*)(const void*)(data_base + rel_off);
    if (blk->magic != PD_BLOCK_MAGIC || pd_heap_is_free(blk) ||
        blk->slot_id != (uint64_t)expected_slot_id ||
        blk->block_size < sizeof(pd_heap_block_t) + PD_HEAP_ALIGN ||
        (blk->block_size % PD_HEAP_ALIGN) != 0 ||
        blk->block_size > hdr->data_capacity - rel_off ||
        hdr->data_used < blk->block_size) {
        return PD_ERR_CORRUPT;
    }

    uint64_t next_rel = rel_off + blk->block_size;
    if (next_rel < hdr->data_capacity) {
        const pd_heap_block_t* next_blk = (const pd_heap_block_t*)(const void*)(data_base + next_rel);
        if (next_blk->magic != PD_BLOCK_MAGIC) {
            return PD_ERR_CORRUPT;
        }
        if (pd_heap_is_free(next_blk)) {
            if (next_blk->block_size > hdr->data_capacity - next_rel) {
                return PD_ERR_CORRUPT;
            }
            uint64_t after_rel = next_rel + next_blk->block_size;
            if (after_rel < hdr->data_capacity) {
                const pd_heap_block_t* after_blk = (const pd_heap_block_t*)(const void*)(data_base + after_rel);
                if (after_blk->magic != PD_BLOCK_MAGIC) {
                    return PD_ERR_CORRUPT;
                }
            }
        }
    }

    if (blk->prev_size > 0) {
        if (blk->prev_size > rel_off || (blk->prev_size % PD_HEAP_ALIGN) != 0) {
            return PD_ERR_CORRUPT;
        }
        const pd_heap_block_t* prev_blk = (const pd_heap_block_t*)(const void*)(data_base + rel_off - blk->prev_size);
        if (prev_blk->magic != PD_BLOCK_MAGIC) {
            return PD_ERR_CORRUPT;
        }
    }
    return PD_OK;
}

static int32_t pd_heap_free_locked(
    pd_arena_t* arena,
    uint64_t payload_arena_off,
    uint32_t expected_slot_id
) {
    int32_t check_rc = pd_heap_can_free_locked(arena, payload_arena_off, expected_slot_id);
    if (check_rc != PD_OK) {
        return check_rc;
    }

    pd_arena_header_t* hdr = arena->hdr;
    uint8_t* data_base = arena->base + hdr->data_offset;
    uint64_t rel_off = payload_arena_off - hdr->data_offset - sizeof(pd_heap_block_t);
    pd_heap_block_t* blk = pd_heap_block_at(data_base, rel_off);

    hdr->data_used -= blk->block_size;
    hdr->free_bytes += blk->block_size;

    blk->flags = PD_BLOCK_FLAG_FREE;
    blk->slot_id = UINT64_MAX;
    blk->req_size = 0;

    /* Coalesce with physically next block if free */
    uint64_t next_rel = rel_off + blk->block_size;
    if (next_rel < hdr->data_capacity) {
        pd_heap_block_t* next_blk = pd_heap_block_at(data_base, next_rel);
        if (next_blk->magic != PD_BLOCK_MAGIC) {
            return PD_ERR_CORRUPT;
        }
        if (pd_heap_is_free(next_blk)) {
            blk->block_size += next_blk->block_size;
            memset(next_blk, 0, sizeof(*next_blk));
            uint64_t after_rel = rel_off + blk->block_size;
            if (after_rel < hdr->data_capacity) {
                pd_heap_block_t* after_blk = pd_heap_block_at(data_base, after_rel);
                if (after_blk->magic != PD_BLOCK_MAGIC) {
                    return PD_ERR_CORRUPT;
                }
                after_blk->prev_size = blk->block_size;
            }
        }
    }

    /* Coalesce with physically previous block if free */
    if (blk->prev_size > 0) {
        if (blk->prev_size > rel_off || (blk->prev_size % PD_HEAP_ALIGN) != 0) {
            return PD_ERR_CORRUPT;
        }
        uint64_t prev_rel = rel_off - blk->prev_size;
        pd_heap_block_t* prev_blk = pd_heap_block_at(data_base, prev_rel);
        if (prev_blk->magic != PD_BLOCK_MAGIC) {
            return PD_ERR_CORRUPT;
        }
        if (pd_heap_is_free(prev_blk)) {
            prev_blk->block_size += blk->block_size;
            memset(blk, 0, sizeof(*blk));
            uint64_t after_rel = prev_rel + prev_blk->block_size;
            if (after_rel < hdr->data_capacity) {
                pd_heap_block_t* after_blk = pd_heap_block_at(data_base, after_rel);
                if (after_blk->magic != PD_BLOCK_MAGIC) {
                    return PD_ERR_CORRUPT;
                }
                after_blk->prev_size = prev_blk->block_size;
            }
        }
    }

    return PD_OK;
}

int32_t pd_verify_heap_locked(pd_arena_t* arena) {
    int32_t vrc = pd_arena_validate_hdr(arena);
    if (vrc != PD_OK) {
        return vrc;
    }

    const pd_arena_header_t* hdr = arena->hdr;
    uint8_t* data_base = arena->base + hdr->data_offset;

    uint64_t rel_off = 0;
    uint64_t expected_prev = 0;
    bool prev_was_free = false;
    uint64_t sum_used = 0;
    uint64_t sum_free = 0;
    uint64_t alloc_blocks = 0;
    uint64_t max_steps = hdr->data_capacity / (sizeof(pd_heap_block_t) + PD_HEAP_ALIGN) + 1ULL;
    uint64_t steps = 0;

    while (rel_off < hdr->data_capacity) {
        if (++steps > max_steps || (rel_off % PD_HEAP_ALIGN) != 0 ||
            rel_off + sizeof(pd_heap_block_t) > hdr->data_capacity) {
            return PD_ERR_CORRUPT;
        }
        const pd_heap_block_t* blk = pd_heap_block_at(data_base, rel_off);
        if (blk->magic != PD_BLOCK_MAGIC ||
            blk->block_size < sizeof(pd_heap_block_t) + PD_HEAP_ALIGN ||
            (blk->block_size % PD_HEAP_ALIGN) != 0 ||
            rel_off + blk->block_size > hdr->data_capacity ||
            blk->prev_size != expected_prev) {
            return PD_ERR_CORRUPT;
        }

        bool is_free = pd_heap_is_free(blk);
        if (is_free) {
            if (prev_was_free || blk->slot_id != UINT64_MAX || blk->req_size != 0) {
                return PD_ERR_CORRUPT;
            }
            sum_free += blk->block_size;
        } else {
            if (blk->slot_id >= PD_MAX_SLOTS || blk->req_size == 0 ||
                sizeof(pd_heap_block_t) + blk->req_size > blk->block_size) {
                return PD_ERR_CORRUPT;
            }
            const pd_buf_desc_t* desc = &arena->slots[blk->slot_id];
            uint64_t expected_off = hdr->data_offset + rel_off + sizeof(pd_heap_block_t);
            if (desc->state == PD_SLOT_FREE || desc->refcount == 0 || desc->generation == 0 ||
                desc->offset != expected_off || desc->size != blk->req_size) {
                return PD_ERR_CORRUPT;
            }
            sum_used += blk->block_size;
            alloc_blocks++;
        }

        expected_prev = blk->block_size;
        prev_was_free = is_free;
        rel_off += blk->block_size;
    }

    if (rel_off != hdr->data_capacity ||
        sum_used != hdr->data_used ||
        sum_free != hdr->free_bytes ||
        sum_used + sum_free != hdr->data_capacity) {
        return PD_ERR_CORRUPT;
    }

    uint32_t active = 0;
    for (uint32_t i = 0; i < PD_MAX_SLOTS; i++) {
        const pd_buf_desc_t* d = &arena->slots[i];
        if (d->slot_id != i || d->generation == 0) {
            return PD_ERR_CORRUPT;
        }
        if (d->state != PD_SLOT_FREE) {
            if (d->state != PD_SLOT_ALLOCATED && d->state != PD_SLOT_PUBLISHED) {
                return PD_ERR_CORRUPT;
            }
            if (d->refcount == 0 || d->size == 0) {
                return PD_ERR_CORRUPT;
            }
            active++;
        } else {
            if (d->refcount != 0) {
                return PD_ERR_CORRUPT;
            }
        }
    }

    if (active != hdr->active_slots || (uint64_t)active != alloc_blocks) {
        return PD_ERR_CORRUPT;
    }

    return PD_OK;
}

pd_arena_t* pd_arena_create(
    const char* name,
    uint64_t arena_bytes,
    uint32_t ring_capacity,
    uint64_t seed,
    int32_t* out_err
) {
    bool is_shm = false;
    const char* resolved_path = NULL;
    int32_t err = pd_resolve_name(name, &is_shm, &resolved_path);
    if (err != PD_OK) {
        if (out_err) *out_err = err;
        return NULL;
    }

    if (ring_capacity < PD_MIN_RING_CAP || (ring_capacity & (ring_capacity - 1u)) != 0u) {
        if (out_err) *out_err = PD_ERR_INVALID;
        return NULL;
    }
    if (arena_bytes == 0 || arena_bytes > (uint64_t)SIZE_MAX || arena_bytes > (uint64_t)INT64_MAX) {
        if (out_err) *out_err = PD_ERR_INVALID;
        return NULL;
    }

    uint64_t slots_offset = PD_ALIGN_UP(sizeof(pd_arena_header_t), PD_HEAP_ALIGN);
    uint64_t slots_bytes = (uint64_t)PD_MAX_SLOTS * sizeof(pd_buf_desc_t);
    uint64_t ring_offset = slots_offset + slots_bytes;
    uint64_t ring_bytes = (uint64_t)ring_capacity * sizeof(pd_event_t);
    uint64_t data_offset = ring_offset + ring_bytes;

    if (arena_bytes < data_offset + PD_MIN_HEAP_BYTES) {
        if (out_err) *out_err = PD_ERR_NOMEM;
        return NULL;
    }

    uint64_t raw_data = arena_bytes - data_offset;
    uint64_t data_capacity = PD_ALIGN_DOWN(raw_data, PD_HEAP_ALIGN);
    if (data_capacity < PD_MIN_HEAP_BYTES) {
        if (out_err) *out_err = PD_ERR_NOMEM;
        return NULL;
    }

    int fd = pd_open_backing(resolved_path, is_shm, O_CREAT | O_EXCL | O_RDWR, 0660);
    if (fd < 0) {
        if (out_err) *out_err = pd_errno_to_status(errno);
        return NULL;
    }

    if (ftruncate(fd, (off_t)arena_bytes) != 0) {
        int saved = errno;
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = pd_errno_to_status(saved);
        return NULL;
    }

    int farc = posix_fallocate(fd, 0, (off_t)arena_bytes);
    if (farc != 0 && farc != EOPNOTSUPP && farc != EINVAL) {
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = pd_errno_to_status(farc);
        return NULL;
    }

    void* map = mmap(NULL, (size_t)arena_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        int saved = errno;
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = pd_errno_to_status(saved);
        return NULL;
    }

    pd_arena_t* arena = calloc(1, sizeof(*arena));
    if (!arena) {
        munmap(map, (size_t)arena_bytes);
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = PD_ERR_NOMEM;
        return NULL;
    }

    memset(map, 0, (size_t)data_offset);

    arena->base = (uint8_t*)map;
    arena->hdr = (pd_arena_header_t*)map;
    arena->slots = (pd_buf_desc_t*)(void*)(arena->base + slots_offset);
    arena->ring = (pd_event_t*)(void*)(arena->base + ring_offset);
    arena->mapped_bytes = arena_bytes;
    arena->fd = fd;
    snprintf(arena->name, sizeof(arena->name), "%s", name);

    pd_arena_header_t* hdr = arena->hdr;

    pthread_mutexattr_t mattr;
    if (pthread_mutexattr_init(&mattr) != 0) {
        free(arena);
        munmap(map, (size_t)arena_bytes);
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = PD_ERR_IO;
        return NULL;
    }
    int mrc = pthread_mutexattr_setpshared(&mattr, PTHREAD_PROCESS_SHARED);
    if (mrc == 0) {
        mrc = pthread_mutexattr_setrobust(&mattr, PTHREAD_MUTEX_ROBUST);
    }
    if (mrc == 0) {
        mrc = pthread_mutex_init(&hdr->lock, &mattr);
    }
    pthread_mutexattr_destroy(&mattr);
    if (mrc != 0) {
        free(arena);
        munmap(map, (size_t)arena_bytes);
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = PD_ERR_IO;
        return NULL;
    }

    hdr->magic = PD_MAGIC;
    hdr->abi_version = PD_ABI_VERSION;
    hdr->total_slots = PD_MAX_SLOTS;
    hdr->active_slots = 0;
    hdr->ring_capacity = ring_capacity;
    hdr->actor_count = 0;
    hdr->arena_bytes = arena_bytes;
    hdr->slots_offset = slots_offset;
    hdr->ring_offset = ring_offset;
    hdr->data_offset = data_offset;
    hdr->data_capacity = data_capacity;
    hdr->data_used = 0;
    hdr->free_bytes = data_capacity;
    hdr->total_events = 0;
    hdr->oldest_retained_seq = 1;
    hdr->lamport_ts = 0;
    hdr->seed = seed;

    uint64_t prng_state = seed;
    hdr->state_hash = pd_prng_next(&prng_state);

    for (uint32_t i = 0; i < PD_MAX_SLOTS; i++) {
        arena->slots[i].slot_id = i;
        arena->slots[i].generation = 1u;
        arena->slots[i].state = PD_SLOT_FREE;
        arena->slots[i].refcount = 0u;
    }

    pd_heap_block_t* init_blk = pd_heap_block_at(arena->base + data_offset, 0);
    memset(init_blk, 0, sizeof(*init_blk));
    init_blk->magic = PD_BLOCK_MAGIC;
    init_blk->flags = PD_BLOCK_FLAG_FREE;
    init_blk->block_size = data_capacity;
    init_blk->prev_size = 0;
    init_blk->slot_id = UINT64_MAX;
    init_blk->req_size = 0;

    uint64_t init_meta[2] = { arena_bytes, (uint64_t)ring_capacity };
    err = pd_ring_append_locked(
        arena,
        0u,
        PD_RUNTIME_C,
        PD_OP_ARENA_INIT,
        UINT32_MAX,
        0u,
        0ULL,
        0u,
        0ULL,
        "arena_init",
        init_meta,
        NULL,
        NULL
    );
    if (err != PD_OK) {
        pthread_mutex_destroy(&hdr->lock);
        free(arena);
        munmap(map, (size_t)arena_bytes);
        close(fd);
        (void)pd_unlink_backing(resolved_path, is_shm);
        if (out_err) *out_err = err;
        return NULL;
    }

    atomic_thread_fence(memory_order_release);
    hdr->initialized = 1u;

    if (out_err) *out_err = PD_OK;
    return arena;
}

pd_arena_t* pd_arena_open(const char* name, int32_t* out_err) {
    bool is_shm = false;
    const char* resolved_path = NULL;
    int32_t err = pd_resolve_name(name, &is_shm, &resolved_path);
    if (err != PD_OK) {
        if (out_err) *out_err = err;
        return NULL;
    }

    int fd = pd_open_backing(resolved_path, is_shm, O_RDWR, 0);
    if (fd < 0) {
        if (out_err) *out_err = pd_errno_to_status(errno);
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        if (out_err) *out_err = pd_errno_to_status(saved);
        return NULL;
    }
    if (st.st_size < (off_t)sizeof(pd_arena_header_t)) {
        close(fd);
        if (out_err) *out_err = PD_ERR_CORRUPT;
        return NULL;
    }

    uint64_t mapped_bytes = (uint64_t)st.st_size;
    void* map = mmap(NULL, (size_t)mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        int saved = errno;
        close(fd);
        if (out_err) *out_err = pd_errno_to_status(saved);
        return NULL;
    }

    pd_arena_t* arena = calloc(1, sizeof(*arena));
    if (!arena) {
        munmap(map, (size_t)mapped_bytes);
        close(fd);
        if (out_err) *out_err = PD_ERR_NOMEM;
        return NULL;
    }

    arena->base = (uint8_t*)map;
    arena->hdr = (pd_arena_header_t*)map;
    arena->mapped_bytes = mapped_bytes;
    arena->fd = fd;
    snprintf(arena->name, sizeof(arena->name), "%s", name);

    err = pd_arena_validate_hdr(arena);
    if (err != PD_OK) {
        free(arena);
        munmap(map, (size_t)mapped_bytes);
        close(fd);
        if (out_err) *out_err = err;
        return NULL;
    }

    arena->slots = (pd_buf_desc_t*)(void*)(arena->base + arena->hdr->slots_offset);
    arena->ring = (pd_event_t*)(void*)(arena->base + arena->hdr->ring_offset);

    if (out_err) *out_err = PD_OK;
    return arena;
}

void pd_arena_close(pd_arena_t* arena) {
    if (!arena) {
        return;
    }
    if (arena->base && arena->mapped_bytes > 0) {
        munmap(arena->base, (size_t)arena->mapped_bytes);
    }
    if (arena->fd >= 0) {
        close(arena->fd);
    }
    free(arena);
}

int32_t pd_arena_unlink(const char* name) {
    bool is_shm = false;
    const char* resolved_path = NULL;
    int32_t err = pd_resolve_name(name, &is_shm, &resolved_path);
    if (err != PD_OK) {
        return err;
    }
    if (pd_unlink_backing(resolved_path, is_shm) != 0) {
        return pd_errno_to_status(errno);
    }
    return PD_OK;
}

int32_t pd_arena_register_actor(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime) {
    if (!arena || runtime == 0u) {
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err != PD_OK) {
        pd_unlock(arena);
        return err;
    }

    pd_arena_header_t* hdr = arena->hdr;
    for (uint32_t i = 0; i < hdr->actor_count && i < PD_MAX_ACTORS; i++) {
        if (hdr->actors[i].active && hdr->actors[i].actor_id == actor_id) {
            err = (hdr->actors[i].runtime == runtime) ? PD_OK : PD_ERR_EXISTS;
            pd_unlock(arena);
            return err;
        }
    }

    if (hdr->actor_count >= PD_MAX_ACTORS) {
        pd_unlock(arena);
        return PD_ERR_NOMEM;
    }

    pd_actor_entry_t* entry = &hdr->actors[hdr->actor_count++];
    entry->actor_id = actor_id;
    entry->runtime = runtime;
    entry->active = 1u;
    entry->reserved = 0u;

    pd_unlock(arena);
    return PD_OK;
}

int32_t pd_arena_stats(pd_arena_t* arena, pd_arena_stats_t* out_stats) {
    if (!arena || !out_stats) {
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err == PD_OK) {
        const pd_arena_header_t* hdr = arena->hdr;
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->arena_bytes = hdr->arena_bytes;
        out_stats->data_capacity = hdr->data_capacity;
        out_stats->data_used = hdr->data_used;
        out_stats->free_bytes = hdr->free_bytes;
        out_stats->total_slots = hdr->total_slots;
        out_stats->active_slots = hdr->active_slots;
        out_stats->ring_capacity = hdr->ring_capacity;
        out_stats->reserved = 0u;
        out_stats->total_events = hdr->total_events;
        out_stats->current_lamport_ts = hdr->lamport_ts;
        out_stats->seed = hdr->seed;
        out_stats->state_hash = hdr->state_hash;
    }

    pd_unlock(arena);
    return err;
}

int32_t pd_arena_verify_heap(pd_arena_t* arena) {
    if (!arena) {
        return PD_ERR_INVALID;
    }
    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }
    err = pd_verify_heap_locked(arena);
    pd_unlock(arena);
    return err;
}

int32_t pd_buf_alloc(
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
) {
    if (!arena || !out_slot_id || !out_generation || size == 0 || ndim > PD_MAX_DIMS) {
        return PD_ERR_INVALID;
    }
    if (ndim > 0 && !shape) {
        return PD_ERR_INVALID;
    }

    int64_t elem_size = 0;
    if (pd_dtype_elem_size(dtype, &elem_size) != PD_OK) {
        return PD_ERR_INVALID;
    }

    int64_t local_shape[PD_MAX_DIMS] = {0, 0, 0, 0};
    int64_t local_strides[PD_MAX_DIMS] = {0, 0, 0, 0};

    for (uint32_t i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            return PD_ERR_INVALID;
        }
        local_shape[i] = shape[i];
    }

    if (ndim > 0) {
        if (strides) {
            bool has_zero = false;
            for (uint32_t i = 0; i < ndim; i++) {
                if (strides[i] < 0) {
                    return PD_ERR_INVALID;
                }
                if (local_shape[i] == 0) {
                    has_zero = true;
                }
                local_strides[i] = strides[i];
            }
            if (!has_zero) {
                uint64_t span = (uint64_t)elem_size;
                for (uint32_t i = 0; i < ndim; i++) {
                    uint64_t steps = (uint64_t)(local_shape[i] - 1);
                    uint64_t st = (uint64_t)local_strides[i];
                    if (steps > 0 && st > (UINT64_MAX - span) / steps) {
                        return PD_ERR_INVALID;
                    }
                    span += steps * st;
                }
                if (span > size) {
                    return PD_ERR_INVALID;
                }
            }
        } else {
            int64_t s = elem_size;
            uint64_t elems = 1ULL;
            for (int i = (int)ndim - 1; i >= 0; i--) {
                local_strides[i] = s;
                if (local_shape[i] > 0 && s > INT64_MAX / local_shape[i]) {
                    return PD_ERR_INVALID;
                }
                if (local_shape[i] == 0) {
                    elems = 0ULL;
                } else if (elems > UINT64_MAX / (uint64_t)local_shape[i]) {
                    return PD_ERR_INVALID;
                } else {
                    elems *= (uint64_t)local_shape[i];
                }
                s *= local_shape[i];
            }
            if (elems > 0 && (uint64_t)elem_size > size / elems) {
                return PD_ERR_INVALID;
            }
        }
    } else if (size < (uint64_t)elem_size) {
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err != PD_OK) {
        pd_unlock(arena);
        return err;
    }

    uint32_t free_slot = UINT32_MAX;
    for (uint32_t i = 0; i < PD_MAX_SLOTS; i++) {
        if (arena->slots[i].state == PD_SLOT_FREE) {
            free_slot = i;
            break;
        }
    }
    if (free_slot == UINT32_MAX) {
        pd_unlock(arena);
        return PD_ERR_NOMEM;
    }

    uint64_t payload_off = 0;
    err = pd_heap_alloc_locked(arena, free_slot, size, &payload_off);
    if (err != PD_OK) {
        pd_unlock(arena);
        return err;
    }

    pd_buf_desc_t* desc = &arena->slots[free_slot];
    if (desc->generation == 0u) {
        desc->generation = 1u;
    }
    desc->slot_id = free_slot;
    desc->state = PD_SLOT_ALLOCATED;
    desc->refcount = 1u;
    desc->dtype = dtype;
    desc->ndim = ndim;
    desc->owner_actor_id = actor_id;
    desc->crc32c = 0u;
    desc->offset = payload_off;
    desc->size = size;
    memcpy(desc->shape, local_shape, sizeof(local_shape));
    memcpy(desc->strides, local_strides, sizeof(local_strides));

    arena->hdr->active_slots++;

    uint64_t alloc_meta[2] = { (uint64_t)dtype, (uint64_t)ndim };
    err = pd_ring_append_locked(
        arena,
        actor_id,
        runtime,
        PD_OP_BUF_ALLOC,
        free_slot,
        desc->generation,
        0ULL,
        0u,
        size,
        NULL,
        alloc_meta,
        NULL,
        NULL
    );

    if (err == PD_OK) {
        *out_slot_id = free_slot;
        *out_generation = desc->generation;
    } else {
        (void)pd_heap_free_locked(arena, payload_off, free_slot);
        desc->state = PD_SLOT_FREE;
        desc->refcount = 0u;
        desc->dtype = 0u;
        desc->ndim = 0u;
        desc->owner_actor_id = 0u;
        desc->crc32c = 0u;
        desc->offset = 0ULL;
        desc->size = 0ULL;
        memset(desc->shape, 0, sizeof(desc->shape));
        memset(desc->strides, 0, sizeof(desc->strides));
        if (arena->hdr->active_slots > 0u) {
            arena->hdr->active_slots--;
        }
    }

    pd_unlock(arena);
    return err;
}

void* pd_buf_data_ptr(
    pd_arena_t* arena,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t* out_size
) {
    if (!arena || slot_id >= PD_MAX_SLOTS) {
        return NULL;
    }

    if (pd_lock(arena) != PD_OK) {
        return NULL;
    }

    void* ptr = NULL;
    if (pd_arena_validate_hdr(arena) == PD_OK) {
        const pd_buf_desc_t* desc = &arena->slots[slot_id];
        if (desc->state != PD_SLOT_FREE &&
            desc->generation == expected_gen &&
            desc->offset >= arena->hdr->data_offset + sizeof(pd_heap_block_t) &&
            desc->offset + desc->size <= arena->hdr->data_offset + arena->hdr->data_capacity) {
            if (out_size) {
                *out_size = desc->size;
            }
            ptr = (void*)(arena->base + desc->offset);
        }
    }

    pd_unlock(arena);
    return ptr;
}

int32_t pd_buf_info(pd_arena_t* arena, uint32_t slot_id, pd_buf_desc_t* out_desc) {
    if (!arena || !out_desc || slot_id >= PD_MAX_SLOTS) {
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err == PD_OK) {
        *out_desc = arena->slots[slot_id];
    }

    pd_unlock(arena);
    return err;
}

int32_t pd_buf_acquire(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen) {
    if (!arena || slot_id >= PD_MAX_SLOTS) {
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err != PD_OK) {
        pd_unlock(arena);
        return err;
    }

    pd_buf_desc_t* desc = &arena->slots[slot_id];
    if (desc->generation != expected_gen) {
        pd_unlock(arena);
        return PD_ERR_STALE_GEN;
    }
    if (desc->state == PD_SLOT_FREE || desc->refcount == 0u) {
        pd_unlock(arena);
        return PD_ERR_NOENT;
    }
    if (desc->refcount == UINT32_MAX) {
        pd_unlock(arena);
        return PD_ERR_OVERFLOW;
    }

    desc->refcount++;
    pd_unlock(arena);
    return PD_OK;
}

int32_t pd_buf_release(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t prev_causal_seq,
    uint64_t* out_seq
) {
    if (!arena || slot_id >= PD_MAX_SLOTS) {
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err != PD_OK) {
        pd_unlock(arena);
        return err;
    }

    pd_buf_desc_t* desc = &arena->slots[slot_id];
    if (desc->generation != expected_gen) {
        pd_unlock(arena);
        return PD_ERR_STALE_GEN;
    }
    if (desc->state == PD_SLOT_FREE || desc->refcount == 0u) {
        pd_unlock(arena);
        return PD_ERR_NOENT;
    }
    err = pd_ring_validate_append_locked(arena, prev_causal_seq);
    if (err != PD_OK) {
        pd_unlock(arena);
        return err;
    }

    uint32_t remaining_refs = desc->refcount - 1u;
    uint32_t buf_crc = desc->crc32c;
    uint64_t buf_size = desc->size;
    uint64_t buf_offset = desc->offset;

    if (remaining_refs == 0u) {
        err = pd_heap_can_free_locked(arena, buf_offset, slot_id);
        if (err != PD_OK) {
            pd_unlock(arena);
            return err;
        }
    }

    uint64_t rel_meta[2] = { (uint64_t)remaining_refs, (remaining_refs == 0u) ? 1ULL : 0ULL };
    err = pd_ring_append_locked(
        arena,
        actor_id,
        runtime,
        PD_OP_BUF_RELEASE,
        slot_id,
        expected_gen,
        prev_causal_seq,
        buf_crc,
        buf_size,
        NULL,
        rel_meta,
        out_seq,
        NULL
    );

    if (err == PD_OK) {
        desc->refcount = remaining_refs;
        if (remaining_refs == 0u) {
            err = pd_heap_free_locked(arena, buf_offset, slot_id);
            if (err == PD_OK) {
                desc->generation = pd_next_generation(desc->generation);
                desc->state = PD_SLOT_FREE;
                desc->dtype = 0u;
                desc->ndim = 0u;
                desc->owner_actor_id = 0u;
                desc->crc32c = 0u;
                desc->offset = 0ULL;
                desc->size = 0ULL;
                memset(desc->shape, 0, sizeof(desc->shape));
                memset(desc->strides, 0, sizeof(desc->strides));
                if (arena->hdr->active_slots > 0u) {
                    arena->hdr->active_slots--;
                }
            }
        }
    }

    pd_unlock(arena);
    return err;
}

const char* pd_strerror(int32_t err) {
    switch ((pd_status_t)err) {
        case PD_OK:
            return "ok";
        case PD_ERR_INVALID:
            return "invalid argument";
        case PD_ERR_NOMEM:
            return "out of memory";
        case PD_ERR_NOENT:
            return "not found";
        case PD_ERR_EXISTS:
            return "already exists";
        case PD_ERR_BUSY:
            return "resource busy";
        case PD_ERR_EMPTY:
            return "ring buffer empty";
        case PD_ERR_CORRUPT:
            return "data or trace corruption detected";
        case PD_ERR_CAUSAL:
            return "causal ordering violation";
        case PD_ERR_STALE_GEN:
            return "stale buffer generation";
        case PD_ERR_IO:
            return "I/O error";
        case PD_ERR_OVERFLOW:
            return "ring buffer overflow";
        default:
            return "unknown error";
    }
}

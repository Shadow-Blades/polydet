#include "polydet_internal.h"

int32_t pd_ring_validate_append_locked(const pd_arena_t* arena, uint64_t prev_causal_seq) {
    const pd_arena_header_t* hdr = arena->hdr;

    if (prev_causal_seq > hdr->total_events) {
        return PD_ERR_CAUSAL;
    }

    if (prev_causal_seq > 0ULL && prev_causal_seq >= hdr->oldest_retained_seq) {
        uint64_t pidx = (prev_causal_seq - 1ULL) & ((uint64_t)hdr->ring_capacity - 1ULL);
        const pd_event_t* parent = &arena->ring[pidx];
        if (parent->seq != prev_causal_seq) {
            return PD_ERR_CORRUPT;
        }
    }
    return PD_OK;
}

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
) {
    pd_arena_header_t* hdr = arena->hdr;

    int32_t vrc = pd_ring_validate_append_locked(arena, prev_causal_seq);
    if (vrc != PD_OK) {
        return vrc;
    }

    uint64_t base_ts = hdr->lamport_ts;
    if (prev_causal_seq > 0ULL && prev_causal_seq >= hdr->oldest_retained_seq) {
        uint64_t pidx = (prev_causal_seq - 1ULL) & ((uint64_t)hdr->ring_capacity - 1ULL);
        const pd_event_t* parent = &arena->ring[pidx];
        if (parent->lamport_ts > base_ts) {
            base_ts = parent->lamport_ts;
        }
    }

    pd_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.seq = hdr->total_events + 1ULL;
    ev.lamport_ts = base_ts + 1ULL;
    ev.prev_causal_seq = prev_causal_seq;
    if (meta) {
        ev.meta[0] = meta[0];
        ev.meta[1] = meta[1];
    }
    ev.actor_id = actor_id;
    ev.runtime = runtime;
    ev.op = op;
    ev.slot_id = slot_id;
    ev.generation = generation;
    ev.payload_crc32c = payload_crc32c;
    ev.payload_bytes = payload_bytes;

    if (tag) {
        size_t len = strnlen(tag, PD_TAG_LEN - 1);
        memcpy(ev.tag, tag, len);
        ev.tag[len] = '\0';
    }

    uint64_t new_hash = pd_state_hash_step(hdr->state_hash, &ev);
    ev.state_hash = new_hash;

    hdr->total_events = ev.seq;
    hdr->lamport_ts = ev.lamport_ts;
    hdr->state_hash = new_hash;

    if (hdr->total_events > (uint64_t)hdr->ring_capacity) {
        hdr->oldest_retained_seq = hdr->total_events - (uint64_t)hdr->ring_capacity + 1ULL;
    } else {
        hdr->oldest_retained_seq = 1ULL;
    }

    uint64_t idx = (ev.seq - 1ULL) & ((uint64_t)hdr->ring_capacity - 1ULL);
    arena->ring[idx] = ev;

    if (out_seq) {
        *out_seq = ev.seq;
    }
    if (out_lamport_ts) {
        *out_lamport_ts = ev.lamport_ts;
    }
    return PD_OK;
}

int32_t pd_publish(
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
    if (prev_causal_seq > arena->hdr->total_events) {
        pd_unlock(arena);
        return PD_ERR_CAUSAL;
    }
    if (desc->offset < arena->hdr->data_offset + sizeof(pd_heap_block_t) ||
        desc->offset + desc->size > arena->hdr->data_offset + arena->hdr->data_capacity) {
        pd_unlock(arena);
        return PD_ERR_CORRUPT;
    }

    uint32_t crc = pd_crc32c(arena->base + desc->offset, desc->size);

    err = pd_ring_append_locked(
        arena,
        actor_id,
        runtime,
        PD_OP_BUF_PUBLISH,
        slot_id,
        desc->generation,
        prev_causal_seq,
        crc,
        desc->size,
        tag,
        meta,
        out_seq,
        out_lamport_ts
    );

    if (err == PD_OK) {
        desc->crc32c = crc;
        desc->state = PD_SLOT_PUBLISHED;
    }

    pd_unlock(arena);
    return err;
}

int32_t pd_consume_next(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint64_t* cursor_seq,
    pd_event_t* out_event
) {
    (void)actor_id;
    (void)runtime;

    if (!arena || !cursor_seq || !out_event) {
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

    const pd_arena_header_t* hdr = arena->hdr;
    uint64_t cur = *cursor_seq;
    if (cur >= hdr->total_events) {
        pd_unlock(arena);
        return PD_ERR_EMPTY;
    }

    uint64_t next_seq = cur + 1ULL;
    if (next_seq < hdr->oldest_retained_seq) {
        pd_unlock(arena);
        return PD_ERR_OVERFLOW;
    }

    uint64_t idx = (next_seq - 1ULL) & ((uint64_t)hdr->ring_capacity - 1ULL);
    const pd_event_t* ev = &arena->ring[idx];
    if (ev->seq != next_seq) {
        pd_unlock(arena);
        return PD_ERR_CORRUPT;
    }

    *out_event = *ev;
    *cursor_seq = ev->seq;

    pd_unlock(arena);
    return PD_OK;
}

int32_t pd_verify_buf_crc(
    pd_arena_t* arena,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint32_t expected_crc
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

    const pd_buf_desc_t* desc = &arena->slots[slot_id];
    if (desc->generation != expected_gen) {
        pd_unlock(arena);
        return PD_ERR_STALE_GEN;
    }
    if (desc->state == PD_SLOT_FREE || desc->refcount == 0u) {
        pd_unlock(arena);
        return PD_ERR_NOENT;
    }
    if (desc->offset < arena->hdr->data_offset + sizeof(pd_heap_block_t) ||
        desc->offset + desc->size > arena->hdr->data_offset + arena->hdr->data_capacity) {
        pd_unlock(arena);
        return PD_ERR_CORRUPT;
    }

    uint32_t live_crc = pd_crc32c(arena->base + desc->offset, desc->size);
    pd_unlock(arena);

    if (live_crc != expected_crc) {
        return PD_ERR_CORRUPT;
    }
    return PD_OK;
}

int32_t pd_log_event(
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
) {
    if (!arena || (op != (uint32_t)PD_OP_BUF_CONSUME &&
                   op != (uint32_t)PD_OP_CUSTOM &&
                   op != (uint32_t)PD_OP_CHECKPOINT)) {
        return PD_ERR_INVALID;
    }
    if (op == (uint32_t)PD_OP_BUF_CONSUME && expected_gen == 0u) {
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

    uint32_t payload_crc = 0u;
    uint64_t payload_bytes = 0ULL;
    if (expected_gen != 0u) {
        if (slot_id >= PD_MAX_SLOTS) {
            pd_unlock(arena);
            return PD_ERR_INVALID;
        }
        const pd_buf_desc_t* desc = &arena->slots[slot_id];
        if (desc->generation != expected_gen) {
            pd_unlock(arena);
            return PD_ERR_STALE_GEN;
        }
        if (desc->state == PD_SLOT_FREE || desc->refcount == 0u) {
            pd_unlock(arena);
            return PD_ERR_NOENT;
        }
        payload_crc = desc->crc32c;
        payload_bytes = desc->size;
    }

    err = pd_ring_append_locked(
        arena,
        actor_id,
        runtime,
        op,
        slot_id,
        expected_gen,
        prev_causal_seq,
        payload_crc,
        payload_bytes,
        tag,
        meta,
        out_seq,
        out_lamport_ts
    );

    pd_unlock(arena);
    return err;
}

uint64_t pd_event_count(pd_arena_t* arena) {
    if (!arena) {
        return 0ULL;
    }
    if (pd_lock(arena) != PD_OK) {
        return 0ULL;
    }
    uint64_t count = 0ULL;
    if (pd_arena_validate_hdr(arena) == PD_OK) {
        count = arena->hdr->total_events;
    }
    pd_unlock(arena);
    return count;
}

int32_t pd_read_event(pd_arena_t* arena, uint64_t seq, pd_event_t* out_event) {
    if (!arena || !out_event || seq == 0ULL) {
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

    const pd_arena_header_t* hdr = arena->hdr;
    if (seq > hdr->total_events) {
        pd_unlock(arena);
        return PD_ERR_NOENT;
    }
    if (seq < hdr->oldest_retained_seq) {
        pd_unlock(arena);
        return PD_ERR_OVERFLOW;
    }

    uint64_t idx = (seq - 1ULL) & ((uint64_t)hdr->ring_capacity - 1ULL);
    const pd_event_t* ev = &arena->ring[idx];
    if (ev->seq != seq) {
        pd_unlock(arena);
        return PD_ERR_CORRUPT;
    }

    *out_event = *ev;
    pd_unlock(arena);
    return PD_OK;
}

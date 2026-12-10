#include "polydet_internal.h"
#include "polydet_crc.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

uint32_t pd_crc32c(const void* data, uint64_t len) {
    return pd_crc32c_fast(data, len);
}

uint64_t pd_prng_next(uint64_t* state) {
    if (!state) {
        return 0ULL;
    }
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

typedef struct pd_trace_verifier {
    uint64_t  first_seq;
    uint64_t  event_count;
    uint64_t  prev_lamport;
    uint64_t  expected_hash;
    uint64_t  causal_edges_checked;
    uint64_t* lamports;
    uint8_t*  slot_state;
    uint32_t* slot_gen;
    bool      full_from_seed;
} pd_trace_verifier_t;

static void pd_report_fail(
    pd_verify_report_t* report,
    int32_t status,
    uint32_t bad_index,
    const char* msg
) {
    if (!report) {
        return;
    }
    report->status = status;
    report->first_bad_index = bad_index;
    snprintf(report->message, sizeof(report->message), "%s", msg ? msg : "verification failed");
}

static int32_t pd_verifier_init(
    pd_trace_verifier_t* v,
    uint64_t seed,
    uint64_t first_seq,
    uint64_t event_count,
    bool full_from_seed
) {
    memset(v, 0, sizeof(*v));
    if (event_count == 0ULL) {
        return PD_ERR_CORRUPT;
    }

    v->lamports = calloc((size_t)event_count, sizeof(uint64_t));
    v->slot_state = calloc(PD_MAX_SLOTS, sizeof(uint8_t));
    v->slot_gen = calloc(PD_MAX_SLOTS, sizeof(uint32_t));
    if (!v->lamports || !v->slot_state || !v->slot_gen) {
        free(v->lamports);
        free(v->slot_state);
        free(v->slot_gen);
        return PD_ERR_NOMEM;
    }

    for (uint32_t i = 0; i < PD_MAX_SLOTS; i++) {
        v->slot_state[i] = PD_SLOT_FREE;
        v->slot_gen[i] = 1u;
    }

    uint64_t prng_s = seed;
    v->first_seq = first_seq;
    v->event_count = event_count;
    v->prev_lamport = 0ULL;
    v->expected_hash = pd_prng_next(&prng_s);
    v->causal_edges_checked = 0ULL;
    v->full_from_seed = full_from_seed;
    return PD_OK;
}

static void pd_verifier_destroy(pd_trace_verifier_t* v) {
    free(v->lamports);
    free(v->slot_state);
    free(v->slot_gen);
    memset(v, 0, sizeof(*v));
}

static int32_t pd_verifier_step(
    pd_trace_verifier_t* v,
    uint64_t idx,
    const pd_event_t* ev,
    pd_verify_report_t* report
) {
    uint64_t expected_seq = v->first_seq + idx;
    uint32_t bad_idx = (idx <= (uint64_t)UINT32_MAX) ? (uint32_t)idx : UINT32_MAX;

    if (ev->seq != expected_seq) {
        pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "non-sequential event seq");
        return PD_ERR_CAUSAL;
    }
    if (ev->lamport_ts <= v->prev_lamport) {
        pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "non-monotonic lamport_ts");
        return PD_ERR_CAUSAL;
    }

    if (ev->prev_causal_seq > 0ULL) {
        if (ev->prev_causal_seq >= ev->seq) {
            pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "causal parent seq >= event seq");
            return PD_ERR_CAUSAL;
        }
        if (ev->prev_causal_seq >= v->first_seq) {
            uint64_t p_idx = ev->prev_causal_seq - v->first_seq;
            if (p_idx >= idx || v->lamports[p_idx] >= ev->lamport_ts) {
                pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "causal parent lamport_ts >= child");
                return PD_ERR_CAUSAL;
            }
        }
        v->causal_edges_checked++;
    }

    if (v->full_from_seed) {
        switch ((pd_op_t)ev->op) {
            case PD_OP_ARENA_INIT:
                if (idx != 0ULL) {
                    pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "PD_OP_ARENA_INIT after seq 1");
                    return PD_ERR_CAUSAL;
                }
                break;
            case PD_OP_BUF_ALLOC:
                if (ev->slot_id >= PD_MAX_SLOTS) {
                    pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "invalid slot_id in BUF_ALLOC");
                    return PD_ERR_CORRUPT;
                }
                if (v->slot_state[ev->slot_id] != PD_SLOT_FREE) {
                    pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "BUF_ALLOC on active slot");
                    return PD_ERR_CAUSAL;
                }
                if (ev->generation != v->slot_gen[ev->slot_id]) {
                    pd_report_fail(report, PD_ERR_STALE_GEN, bad_idx, "BUF_ALLOC generation mismatch");
                    return PD_ERR_STALE_GEN;
                }
                v->slot_state[ev->slot_id] = PD_SLOT_ALLOCATED;
                break;
            case PD_OP_BUF_PUBLISH:
                if (ev->slot_id >= PD_MAX_SLOTS) {
                    pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "invalid slot_id in BUF_PUBLISH");
                    return PD_ERR_CORRUPT;
                }
                if (v->slot_state[ev->slot_id] == PD_SLOT_FREE) {
                    pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "BUF_PUBLISH on free slot");
                    return PD_ERR_CAUSAL;
                }
                if (ev->generation != v->slot_gen[ev->slot_id]) {
                    pd_report_fail(report, PD_ERR_STALE_GEN, bad_idx, "BUF_PUBLISH generation mismatch");
                    return PD_ERR_STALE_GEN;
                }
                v->slot_state[ev->slot_id] = PD_SLOT_PUBLISHED;
                break;
            case PD_OP_BUF_RELEASE:
                if (ev->slot_id >= PD_MAX_SLOTS) {
                    pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "invalid slot_id in BUF_RELEASE");
                    return PD_ERR_CORRUPT;
                }
                if (v->slot_state[ev->slot_id] == PD_SLOT_FREE) {
                    pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "BUF_RELEASE on free slot");
                    return PD_ERR_CAUSAL;
                }
                if (ev->generation != v->slot_gen[ev->slot_id]) {
                    pd_report_fail(report, PD_ERR_STALE_GEN, bad_idx, "BUF_RELEASE generation mismatch");
                    return PD_ERR_STALE_GEN;
                }
                if (ev->meta[0] == 0ULL) {
                    v->slot_state[ev->slot_id] = PD_SLOT_FREE;
                    v->slot_gen[ev->slot_id] = pd_next_generation(v->slot_gen[ev->slot_id]);
                }
                break;
            case PD_OP_BUF_CONSUME:
            case PD_OP_CUSTOM:
            case PD_OP_CHECKPOINT:
                if (ev->generation != 0u) {
                    if (ev->slot_id >= PD_MAX_SLOTS) {
                        pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "invalid slot_id in event");
                        return PD_ERR_CORRUPT;
                    }
                    if (v->slot_state[ev->slot_id] == PD_SLOT_FREE) {
                        pd_report_fail(report, PD_ERR_CAUSAL, bad_idx, "event references free slot");
                        return PD_ERR_CAUSAL;
                    }
                    if (ev->generation != v->slot_gen[ev->slot_id]) {
                        pd_report_fail(report, PD_ERR_STALE_GEN, bad_idx, "event generation mismatch");
                        return PD_ERR_STALE_GEN;
                    }
                }
                break;
            default:
                pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "unknown event opcode");
                return PD_ERR_CORRUPT;
        }
    }

    for (size_t i = 0; i < sizeof(ev->reserved); i++) {
        if (ev->reserved[i] != 0u) {
            pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "non-zero reserved bytes in event");
            return PD_ERR_CORRUPT;
        }
    }

    if (v->full_from_seed || idx > 0ULL) {
        v->expected_hash = pd_state_hash_step(v->expected_hash, ev);
        if (ev->state_hash != v->expected_hash) {
            pd_report_fail(report, PD_ERR_CORRUPT, bad_idx, "state_hash mismatch");
            return PD_ERR_CORRUPT;
        }
    } else {
        v->expected_hash = ev->state_hash;
    }

    v->lamports[idx] = ev->lamport_ts;
    v->prev_lamport = ev->lamport_ts;
    return PD_OK;
}

int32_t pd_trace_export(pd_arena_t* arena, const char* path) {
    if (!arena || !path || path[0] == '\0') {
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
    if (hdr->oldest_retained_seq > 1ULL || hdr->total_events > (uint64_t)hdr->ring_capacity) {
        pd_unlock(arena);
        return PD_ERR_OVERFLOW;
    }
    if (hdr->total_events == 0ULL) {
        pd_unlock(arena);
        return PD_ERR_CORRUPT;
    }

    uint64_t count = hdr->total_events;
    uint64_t seed = hdr->seed;
    uint64_t final_hash = hdr->state_hash;

    pd_event_t* snapshot = malloc((size_t)count * sizeof(pd_event_t));
    if (!snapshot) {
        pd_unlock(arena);
        return PD_ERR_NOMEM;
    }

    for (uint64_t i = 0; i < count; i++) {
        uint64_t idx = i & ((uint64_t)hdr->ring_capacity - 1ULL);
        snapshot[i] = arena->ring[idx];
    }

    pd_unlock(arena);

    pd_trace_file_header_t thdr;
    memset(&thdr, 0, sizeof(thdr));
    thdr.magic = PD_TRACE_MAGIC;
    thdr.abi_version = PD_ABI_VERSION;
    thdr.seed = seed;
    thdr.event_count = count;
    thdr.first_seq = 1ULL;
    thdr.final_state_hash = final_hash;
    thdr.header_crc32c = 0u;
    thdr.reserved = 0u;
    thdr.header_crc32c = pd_crc32c(&thdr, sizeof(thdr));

    size_t path_len = strlen(path);
    size_t tmp_cap = path_len + 48u;
    char* tmp_path = malloc(tmp_cap);
    if (!tmp_path) {
        free(snapshot);
        return PD_ERR_NOMEM;
    }
    snprintf(tmp_path, tmp_cap, "%s.tmp.%ld", path, (long)getpid());

    FILE* fp = fopen(tmp_path, "wb");
    if (!fp) {
        free(tmp_path);
        free(snapshot);
        return PD_ERR_IO;
    }

    size_t w1 = fwrite(&thdr, sizeof(thdr), 1, fp);
    size_t w2 = fwrite(snapshot, sizeof(pd_event_t), (size_t)count, fp);
    int fflush_rc = fflush(fp);
    int fclose_rc = fclose(fp);
    free(snapshot);

    if (w1 != 1 || w2 != (size_t)count || fflush_rc != 0 || fclose_rc != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return PD_ERR_IO;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return PD_ERR_IO;
    }
    free(tmp_path);
    return PD_OK;
}

int32_t pd_trace_verify_arena(pd_arena_t* arena, pd_verify_report_t* out_report) {
    pd_verify_report_t report;
    memset(&report, 0, sizeof(report));

    if (!arena) {
        pd_report_fail(&report, PD_ERR_INVALID, 0u, "null arena");
        if (out_report) *out_report = report;
        return PD_ERR_INVALID;
    }

    int32_t err = pd_lock(arena);
    if (err != PD_OK) {
        pd_report_fail(&report, err, 0u, "failed to acquire arena lock");
        if (out_report) *out_report = report;
        return err;
    }

    err = pd_arena_validate_hdr(arena);
    if (err != PD_OK) {
        pd_unlock(arena);
        pd_report_fail(&report, err, 0u, "invalid arena header");
        if (out_report) *out_report = report;
        return err;
    }

    const pd_arena_header_t* hdr = arena->hdr;
    if (hdr->total_events == 0ULL || hdr->oldest_retained_seq == 0ULL ||
        hdr->oldest_retained_seq > hdr->total_events) {
        pd_unlock(arena);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "corrupt event range");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    uint64_t first_seq = hdr->oldest_retained_seq;
    uint64_t count = hdr->total_events - first_seq + 1ULL;
    bool full_from_seed = (first_seq == 1ULL);

    pd_trace_verifier_t v;
    err = pd_verifier_init(&v, hdr->seed, first_seq, count, full_from_seed);
    if (err != PD_OK) {
        pd_unlock(arena);
        pd_report_fail(&report, err, 0u, "verifier allocation failed");
        if (out_report) *out_report = report;
        return err;
    }

    for (uint64_t i = 0; i < count; i++) {
        uint64_t seq = first_seq + i;
        uint64_t idx = (seq - 1ULL) & ((uint64_t)hdr->ring_capacity - 1ULL);
        const pd_event_t* ev = &arena->ring[idx];
        err = pd_verifier_step(&v, i, ev, &report);
        if (err != PD_OK) {
            report.event_count = i;
            report.causal_edges_checked = v.causal_edges_checked;
            report.final_state_hash = v.expected_hash;
            pd_verifier_destroy(&v);
            pd_unlock(arena);
            if (out_report) *out_report = report;
            return err;
        }
    }

    if (v.expected_hash != hdr->state_hash) {
        pd_report_fail(&report, PD_ERR_CORRUPT, (uint32_t)(count - 1ULL), "arena final state_hash mismatch");
        report.event_count = count;
        report.causal_edges_checked = v.causal_edges_checked;
        report.final_state_hash = v.expected_hash;
        pd_verifier_destroy(&v);
        pd_unlock(arena);
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    uint64_t buffers_checked = 0ULL;
    for (uint32_t s = 0; s < PD_MAX_SLOTS; s++) {
        const pd_buf_desc_t* d = &arena->slots[s];
        if (full_from_seed) {
            if (d->state != v.slot_state[s]) {
                pd_report_fail(&report, PD_ERR_CORRUPT, s, "slot state diverges from event trace");
                report.event_count = count;
                report.causal_edges_checked = v.causal_edges_checked;
                report.buffers_checked = buffers_checked;
                report.final_state_hash = v.expected_hash;
                pd_verifier_destroy(&v);
                pd_unlock(arena);
                if (out_report) *out_report = report;
                return PD_ERR_CORRUPT;
            }
            if (d->generation != v.slot_gen[s]) {
                pd_report_fail(&report, PD_ERR_STALE_GEN, s, "slot generation diverges from event trace");
                report.event_count = count;
                report.causal_edges_checked = v.causal_edges_checked;
                report.buffers_checked = buffers_checked;
                report.final_state_hash = v.expected_hash;
                pd_verifier_destroy(&v);
                pd_unlock(arena);
                if (out_report) *out_report = report;
                return PD_ERR_STALE_GEN;
            }
        }
        if (d->state == PD_SLOT_PUBLISHED) {
            if (d->offset < hdr->data_offset + sizeof(pd_heap_block_t) ||
                d->offset + d->size > hdr->data_offset + hdr->data_capacity) {
                pd_report_fail(&report, PD_ERR_CORRUPT, s, "published slot bounds invalid");
                report.event_count = count;
                report.causal_edges_checked = v.causal_edges_checked;
                report.buffers_checked = buffers_checked;
                report.final_state_hash = v.expected_hash;
                pd_verifier_destroy(&v);
                pd_unlock(arena);
                if (out_report) *out_report = report;
                return PD_ERR_CORRUPT;
            }
            uint32_t live_crc = pd_crc32c(arena->base + d->offset, d->size);
            if (live_crc != d->crc32c) {
                pd_report_fail(&report, PD_ERR_CORRUPT, s, "published buffer payload CRC32C mismatch");
                report.event_count = count;
                report.causal_edges_checked = v.causal_edges_checked;
                report.buffers_checked = buffers_checked;
                report.final_state_hash = v.expected_hash;
                pd_verifier_destroy(&v);
                pd_unlock(arena);
                if (out_report) *out_report = report;
                return PD_ERR_CORRUPT;
            }
            buffers_checked++;
        }
    }

    report.event_count = count;
    report.causal_edges_checked = v.causal_edges_checked;
    report.buffers_checked = buffers_checked;
    report.final_state_hash = v.expected_hash;
    report.status = PD_OK;
    report.first_bad_index = 0u;
    snprintf(report.message, sizeof(report.message), "Arena trace verified OK");

    pd_verifier_destroy(&v);
    pd_unlock(arena);
    if (out_report) *out_report = report;
    return PD_OK;
}

int32_t pd_trace_verify_file(const char* path, pd_verify_report_t* out_report) {
    pd_verify_report_t report;
    memset(&report, 0, sizeof(report));

    if (!path || path[0] == '\0') {
        pd_report_fail(&report, PD_ERR_INVALID, 0u, "invalid trace path");
        if (out_report) *out_report = report;
        return PD_ERR_INVALID;
    }

    FILE* fp = fopen(path, "rb");
    if (!fp) {
        int32_t err = (errno == ENOENT) ? PD_ERR_NOENT : PD_ERR_IO;
        pd_report_fail(&report, err, 0u, "failed to open trace file");
        if (out_report) *out_report = report;
        return err;
    }

    struct stat st;
    if (fstat(fileno(fp), &st) != 0) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_IO, 0u, "fstat failed on trace file");
        if (out_report) *out_report = report;
        return PD_ERR_IO;
    }

    pd_trace_file_header_t thdr;
    if (fread(&thdr, sizeof(thdr), 1, fp) != 1) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "truncated trace header");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    if (thdr.magic != PD_TRACE_MAGIC || thdr.abi_version != PD_ABI_VERSION) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "invalid trace magic or ABI version");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    pd_trace_file_header_t check_hdr = thdr;
    check_hdr.header_crc32c = 0u;
    uint32_t expected_hcrc = pd_crc32c(&check_hdr, sizeof(check_hdr));
    if (expected_hcrc != thdr.header_crc32c) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "trace header CRC32C mismatch");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    if (thdr.event_count == 0ULL || thdr.first_seq != 1ULL) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "invalid event_count or first_seq");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    if (thdr.event_count > (UINT64_MAX - sizeof(thdr)) / sizeof(pd_event_t)) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "trace event_count overflow");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    uint64_t expected_file_bytes = (uint64_t)sizeof(thdr) + thdr.event_count * (uint64_t)sizeof(pd_event_t);
    if ((uint64_t)st.st_size != expected_file_bytes) {
        fclose(fp);
        pd_report_fail(&report, PD_ERR_CORRUPT, 0u, "trace file size mismatch");
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    pd_trace_verifier_t v;
    int32_t err = pd_verifier_init(&v, thdr.seed, thdr.first_seq, thdr.event_count, true);
    if (err != PD_OK) {
        fclose(fp);
        pd_report_fail(&report, err, 0u, "verifier allocation failed");
        if (out_report) *out_report = report;
        return err;
    }

    for (uint64_t i = 0; i < thdr.event_count; i++) {
        pd_event_t ev;
        if (fread(&ev, sizeof(ev), 1, fp) != 1) {
            pd_report_fail(&report, PD_ERR_CORRUPT, (uint32_t)i, "unexpected EOF reading event");
            report.event_count = i;
            report.causal_edges_checked = v.causal_edges_checked;
            report.final_state_hash = v.expected_hash;
            pd_verifier_destroy(&v);
            fclose(fp);
            if (out_report) *out_report = report;
            return PD_ERR_CORRUPT;
        }
        err = pd_verifier_step(&v, i, &ev, &report);
        if (err != PD_OK) {
            report.event_count = i;
            report.causal_edges_checked = v.causal_edges_checked;
            report.final_state_hash = v.expected_hash;
            pd_verifier_destroy(&v);
            fclose(fp);
            if (out_report) *out_report = report;
            return err;
        }
    }

    fclose(fp);

    if (v.expected_hash != thdr.final_state_hash) {
        pd_report_fail(
            &report,
            PD_ERR_CORRUPT,
            (uint32_t)(thdr.event_count - 1ULL),
            "header final_state_hash mismatch"
        );
        report.event_count = thdr.event_count;
        report.causal_edges_checked = v.causal_edges_checked;
        report.final_state_hash = v.expected_hash;
        pd_verifier_destroy(&v);
        if (out_report) *out_report = report;
        return PD_ERR_CORRUPT;
    }

    report.event_count = thdr.event_count;
    report.causal_edges_checked = v.causal_edges_checked;
    report.buffers_checked = 0ULL;
    report.final_state_hash = v.expected_hash;
    report.status = PD_OK;
    report.first_bad_index = 0u;
    snprintf(report.message, sizeof(report.message), "Trace file verified OK");

    pd_verifier_destroy(&v);
    if (out_report) *out_report = report;
    return PD_OK;
}

int32_t pd_trace_replay_file(
    const char* path,
    uint64_t* out_replayed_events,
    uint64_t* out_final_state_hash,
    pd_verify_report_t* out_report
) {
    pd_verify_report_t report;
    int32_t err = pd_trace_verify_file(path, &report);
    if (out_report) {
        *out_report = report;
    }
    if (err == PD_OK) {
        if (out_replayed_events) {
            *out_replayed_events = report.event_count;
        }
        if (out_final_state_hash) {
            *out_final_state_hash = report.final_state_hash;
        }
    } else {
        if (out_replayed_events) {
            *out_replayed_events = 0ULL;
        }
        if (out_final_state_hash) {
            *out_final_state_hash = 0ULL;
        }
    }
    return err;
}

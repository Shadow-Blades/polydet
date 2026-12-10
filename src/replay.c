#include "polydet_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static const uint32_t pd_crc32c_table[256] = {
    0x00000000u, 0xF26B8303u, 0xE13B70F7u, 0x1350F3F4u,
    0xC79A971Fu, 0x35F1141Cu, 0x26A1E7E8u, 0xD4CA64EBu,
    0x8AD958CFu, 0x78B2DBCCu, 0x6BE22838u, 0x9989AB3Bu,
    0x4D43CFD0u, 0xBF284CD3u, 0xAC78BF27u, 0x5E133C24u,
    0x105EC76Fu, 0xE235446Cu, 0xF165B798u, 0x030E349Bu,
    0xD7C45070u, 0x25AFD373u, 0x36FF2087u, 0xC494A384u,
    0x9A879FA0u, 0x68EC1CA3u, 0x7BBCEF57u, 0x89D76C54u,
    0x5D1D08BFu, 0xAF768BBCu, 0xBC267848u, 0x4E4DFB4Bu,
    0x20BD8EDEu, 0xD2D60DDDu, 0xC186FE29u, 0x33ED7D2Au,
    0xE72719C1u, 0x154C9AC2u, 0x061C6936u, 0xF477EA35u,
    0xAA64D611u, 0x580F5512u, 0x4B5FA6E6u, 0xB93425E5u,
    0x6DFE410Eu, 0x9F95C20Du, 0x8CC531F9u, 0x7EAEB2FAu,
    0x30E349B1u, 0xC288CAB2u, 0xD1D83946u, 0x23B3BA45u,
    0xF779DEAEu, 0x05125DADu, 0x1642AE59u, 0xE4292D5Au,
    0xBA3A117Eu, 0x4851927Du, 0x5B016189u, 0xA96AE28Au,
    0x7DA08661u, 0x8FCB0562u, 0x9C9BF696u, 0x6EF07595u,
    0x417B1DBCu, 0xB3109EBFu, 0xA0406D4Bu, 0x522BEE48u,
    0x86E18AA3u, 0x748A09A0u, 0x67DAFA54u, 0x95B17957u,
    0xCBA24573u, 0x39C9C670u, 0x2A993584u, 0xD8F2B687u,
    0x0C38D26Cu, 0xFE53516Fu, 0xED03A29Bu, 0x1F682198u,
    0x5125DAD3u, 0xA34E59D0u, 0xB01EAA24u, 0x42752927u,
    0x96BF4DCCu, 0x64D4CECFu, 0x77843D3Bu, 0x85EFBE38u,
    0xDBFC821Cu, 0x2997011Fu, 0x3AC7F2EBu, 0xC8AC71E8u,
    0x1C661503u, 0xEE0D9600u, 0xFD5D65F4u, 0x0F36E6F7u,
    0x61C69362u, 0x93AD1061u, 0x80FDE395u, 0x72966096u,
    0xA65C047Du, 0x5437877Eu, 0x4767748Au, 0xB50CF789u,
    0xEB1FCBADu, 0x197448AEu, 0x0A24BB5Au, 0xF84F3859u,
    0x2C855CB2u, 0xDEEEDFB1u, 0xCDBE2C45u, 0x3FD5AF46u,
    0x7198540Du, 0x83F3D70Eu, 0x90A324FAu, 0x62C8A7F9u,
    0xB602C312u, 0x44694011u, 0x5739B3E5u, 0xA55230E6u,
    0xFB410CC2u, 0x092A8FC1u, 0x1A7A7C35u, 0xE811FF36u,
    0x3CDB9BDDu, 0xCEB018DEu, 0xDDE0EB2Au, 0x2F8B6829u,
    0x82F63B78u, 0x709DB87Bu, 0x63CD4B8Fu, 0x91A6C88Cu,
    0x456CAC67u, 0xB7072F64u, 0xA457DC90u, 0x563C5F93u,
    0x082F63B7u, 0xFA44E0B4u, 0xE9141340u, 0x1B7F9043u,
    0xCFB5F4A8u, 0x3DDE77ABu, 0x2E8E845Fu, 0xDCE5075Cu,
    0x92A8FC17u, 0x60C37F14u, 0x73938CE0u, 0x81F80FE3u,
    0x55326B08u, 0xA759E80Bu, 0xB4091BFFu, 0x466298FCu,
    0x1871A4D8u, 0xEA1A27DBu, 0xF94AD42Fu, 0x0B21572Cu,
    0xDFEB33C7u, 0x2D80B0C4u, 0x3ED04330u, 0xCCBBC033u,
    0xA24BB5A6u, 0x502036A5u, 0x4370C551u, 0xB11B4652u,
    0x65D122B9u, 0x97BAA1BAu, 0x84EA524Eu, 0x7681D14Du,
    0x2892ED69u, 0xDAF96E6Au, 0xC9A99D9Eu, 0x3BC21E9Du,
    0xEF087A76u, 0x1D63F975u, 0x0E330A81u, 0xFC588982u,
    0xB21572C9u, 0x407EF1CAu, 0x532E023Eu, 0xA145813Du,
    0x758FE5D6u, 0x87E466D5u, 0x94B49521u, 0x66DF1622u,
    0x38CC2A06u, 0xCAA7A905u, 0xD9F75AF1u, 0x2B9CD9F2u,
    0xFF56BD19u, 0x0D3D3E1Au, 0x1E6DCDEEu, 0xEC064EEDu,
    0xC38D26C4u, 0x31E6A5C7u, 0x22B65633u, 0xD0DDD530u,
    0x0417B1DBu, 0xF67C32D8u, 0xE52CC12Cu, 0x1747422Fu,
    0x49547E0Bu, 0xBB3FFD08u, 0xA86F0EFCu, 0x5A048DFFu,
    0x8ECEE914u, 0x7CA56A17u, 0x6FF599E3u, 0x9D9E1AE0u,
    0xD3D3E1ABu, 0x21B862A8u, 0x32E8915Cu, 0xC083125Fu,
    0x144976B4u, 0xE622F5B7u, 0xF5720643u, 0x07198540u,
    0x590AB964u, 0xAB613A67u, 0xB831C993u, 0x4A5A4A90u,
    0x9E902E7Bu, 0x6CFBAD78u, 0x7FAB5E8Cu, 0x8DC0DD8Fu,
    0xE330A81Au, 0x115B2B19u, 0x020BD8EDu, 0xF0605BEEu,
    0x24AA3F05u, 0xD6C1BC06u, 0xC5914FF2u, 0x37FACCF1u,
    0x69E9F0D5u, 0x9B8273D6u, 0x88D28022u, 0x7AB90321u,
    0xAE7367CAu, 0x5C18E4C9u, 0x4F48173Du, 0xBD23943Eu,
    0xF36E6F75u, 0x0105EC76u, 0x12551F82u, 0xE03E9C81u,
    0x34F4F86Au, 0xC69F7B69u, 0xD5CF889Du, 0x27A40B9Eu,
    0x79B737BAu, 0x8BDCB4B9u, 0x988C474Du, 0x6AE7C44Eu,
    0xBE2DA0A5u, 0x4C4623A6u, 0x5F16D052u, 0xAD7D5351u
};

static pthread_once_t pd_crc32c_once = PTHREAD_ONCE_INIT;
static uint32_t pd_crc32c_tables[8][256];

static void pd_crc32c_init_tables(void) {
    for (uint32_t i = 0; i < 256u; i++) {
        pd_crc32c_tables[0][i] = pd_crc32c_table[i];
    }
    for (uint32_t t = 1; t < 8u; t++) {
        for (uint32_t i = 0; i < 256u; i++) {
            uint32_t prev = pd_crc32c_tables[t - 1u][i];
            pd_crc32c_tables[t][i] = (prev >> 8) ^ pd_crc32c_tables[0][prev & 0xFFu];
        }
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("sse4.2")))
static uint32_t pd_crc32c_hw(const uint8_t* p, uint64_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    while (len > 0ULL && (((uintptr_t)p) & 7u) != 0u) {
        crc = __builtin_ia32_crc32qi(crc, *p++);
        len--;
    }
    uint64_t crc64 = (uint64_t)crc;
    while (len >= 8ULL) {
        uint64_t chunk = 0;
        memcpy(&chunk, p, sizeof(chunk));
        crc64 = __builtin_ia32_crc32di(crc64, chunk);
        p += 8;
        len -= 8ULL;
    }
    crc = (uint32_t)crc64;
    while (len > 0ULL) {
        crc = __builtin_ia32_crc32qi(crc, *p++);
        len--;
    }
    return crc ^ 0xFFFFFFFFu;
}
#endif

static uint32_t pd_crc32c_sw(const uint8_t* p, uint64_t len) {
    (void)pthread_once(&pd_crc32c_once, pd_crc32c_init_tables);
    uint32_t crc = 0xFFFFFFFFu;

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    while (len > 0ULL && (((uintptr_t)p) & 7u) != 0u) {
        crc = pd_crc32c_tables[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        len--;
    }
    while (len >= 8ULL) {
        uint64_t chunk = 0;
        memcpy(&chunk, p, sizeof(chunk));
        crc ^= (uint32_t)chunk;
        uint32_t hi = (uint32_t)(chunk >> 32);
        crc = pd_crc32c_tables[7][crc & 0xFFu] ^
              pd_crc32c_tables[6][(crc >> 8) & 0xFFu] ^
              pd_crc32c_tables[5][(crc >> 16) & 0xFFu] ^
              pd_crc32c_tables[4][(crc >> 24) & 0xFFu] ^
              pd_crc32c_tables[3][hi & 0xFFu] ^
              pd_crc32c_tables[2][(hi >> 8) & 0xFFu] ^
              pd_crc32c_tables[1][(hi >> 16) & 0xFFu] ^
              pd_crc32c_tables[0][(hi >> 24) & 0xFFu];
        p += 8;
        len -= 8ULL;
    }
#endif
    while (len > 0ULL) {
        crc = pd_crc32c_tables[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        len--;
    }
    return crc ^ 0xFFFFFFFFu;
}

uint32_t pd_crc32c(const void* data, uint64_t len) {
    if (len == 0ULL || !data) {
        return 0u;
    }
    const uint8_t* p = (const uint8_t*)data;
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("sse4.2")) {
        return pd_crc32c_hw(p, len);
    }
#endif
    return pd_crc32c_sw(p, len);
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

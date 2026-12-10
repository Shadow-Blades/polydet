"""Low-level CFFI bindings, library loader, and PolyDet exception hierarchy."""

from __future__ import annotations

import os
import threading
from enum import IntEnum
from pathlib import Path
from typing import Any

from cffi import FFI

PD_MAGIC = 0x50444554
PD_TRACE_MAGIC = 0x50445452
PD_ABI_VERSION = 1
PD_MAX_DIMS = 4
PD_TAG_LEN = 32
PD_MAX_ACTORS = 64
PD_MAX_SLOTS = 4096
PD_MIN_RING_CAP = 64
PD_CRC_PAGE_SIZE = 4096
PD_FAST_RING_MAGIC = 0x50444652
PD_FAST_RING_MIN_CAP = 16

CDEF = """
#define PD_MAGIC             0x50444554u
#define PD_TRACE_MAGIC       0x50445452u
#define PD_ABI_VERSION       1u
#define PD_MAX_DIMS          4
#define PD_TAG_LEN           32
#define PD_MAX_ACTORS        64
#define PD_MAX_SLOTS         4096
#define PD_MIN_RING_CAP      64u
#define PD_CRC_PAGE_SIZE     4096ULL
#define PD_FAST_RING_MAGIC   0x50444652u
#define PD_FAST_RING_MIN_CAP 16u

typedef enum pd_status {
    PD_OK            =  0,
    PD_ERR_INVALID   = -1,
    PD_ERR_NOMEM     = -2,
    PD_ERR_NOENT     = -3,
    PD_ERR_EXISTS    = -4,
    PD_ERR_BUSY      = -5,
    PD_ERR_EMPTY     = -6,
    PD_ERR_CORRUPT   = -7,
    PD_ERR_CAUSAL    = -8,
    PD_ERR_STALE_GEN = -9,
    PD_ERR_IO        = -10,
    PD_ERR_OVERFLOW  = -11
} pd_status_t;

typedef enum pd_dtype {
    PD_DTYPE_BYTES   = 0,
    PD_DTYPE_UINT8   = 1,
    PD_DTYPE_INT32   = 2,
    PD_DTYPE_INT64   = 3,
    PD_DTYPE_FLOAT32 = 4,
    PD_DTYPE_FLOAT64 = 5
} pd_dtype_t;

typedef enum pd_runtime {
    PD_RUNTIME_C      = 1,
    PD_RUNTIME_PYTHON = 2,
    PD_RUNTIME_RUBY   = 3,
    PD_RUNTIME_GO     = 4,
    PD_RUNTIME_R      = 5
} pd_runtime_t;

typedef enum pd_op {
    PD_OP_ARENA_INIT  = 1,
    PD_OP_BUF_ALLOC   = 2,
    PD_OP_BUF_PUBLISH = 3,
    PD_OP_BUF_CONSUME = 4,
    PD_OP_BUF_RELEASE = 5,
    PD_OP_CUSTOM      = 6,
    PD_OP_CHECKPOINT  = 7
} pd_op_t;

typedef enum pd_slot_state {
    PD_SLOT_FREE      = 0,
    PD_SLOT_ALLOCATED = 1,
    PD_SLOT_PUBLISHED = 2
} pd_slot_state_t;

typedef struct pd_buf_desc {
    uint32_t slot_id;
    uint32_t generation;
    uint32_t state;
    uint32_t refcount;
    uint32_t dtype;
    uint32_t ndim;
    uint32_t owner_actor_id;
    uint32_t crc32c;
    uint64_t offset;
    uint64_t size;
    int64_t  shape[4];
    int64_t  strides[4];
} pd_buf_desc_t;

typedef struct pd_event {
    uint64_t seq;
    uint64_t lamport_ts;
    uint64_t prev_causal_seq;
    uint64_t meta[2];
    uint32_t actor_id;
    uint32_t runtime;
    uint32_t op;
    uint32_t slot_id;
    uint32_t generation;
    uint32_t payload_crc32c;
    uint64_t payload_bytes;
    char     tag[32];
    uint64_t state_hash;
    uint8_t  reserved[16];
} pd_event_t;

typedef struct pd_arena_stats {
    uint64_t arena_bytes;
    uint64_t data_capacity;
    uint64_t data_used;
    uint64_t free_bytes;
    uint32_t total_slots;
    uint32_t active_slots;
    uint32_t ring_capacity;
    uint32_t reserved;
    uint64_t total_events;
    uint64_t current_lamport_ts;
    uint64_t seed;
    uint64_t state_hash;
} pd_arena_stats_t;

typedef struct pd_verify_report {
    uint64_t event_count;
    uint64_t causal_edges_checked;
    uint64_t buffers_checked;
    uint64_t final_state_hash;
    int32_t  status;
    uint32_t first_bad_index;
    char     message[128];
} pd_verify_report_t;

typedef struct pd_arena pd_arena_t;

pd_arena_t* pd_arena_create(
    const char* name,
    uint64_t arena_bytes,
    uint32_t ring_capacity,
    uint64_t seed,
    int32_t* out_err
);
pd_arena_t* pd_arena_open(const char* name, int32_t* out_err);
void        pd_arena_close(pd_arena_t* arena);
int32_t     pd_arena_unlink(const char* name);
int32_t     pd_arena_register_actor(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime);
int32_t     pd_arena_stats(pd_arena_t* arena, pd_arena_stats_t* out_stats);
int32_t     pd_arena_verify_heap(pd_arena_t* arena);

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
);
void*   pd_buf_data_ptr(
    pd_arena_t* arena,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t* out_size
);
int32_t pd_buf_info(pd_arena_t* arena, uint32_t slot_id, pd_buf_desc_t* out_desc);
int32_t pd_buf_acquire(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen);
int32_t pd_buf_release(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint32_t slot_id,
    uint32_t expected_gen,
    uint64_t prev_causal_seq,
    uint64_t* out_seq
);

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
);
int32_t pd_consume_next(
    pd_arena_t* arena,
    uint32_t actor_id,
    uint32_t runtime,
    uint64_t* cursor_seq,
    pd_event_t* out_event
);
int32_t pd_verify_buf_crc(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen, uint32_t expected_crc);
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
);
uint64_t pd_event_count(pd_arena_t* arena);
int32_t  pd_read_event(pd_arena_t* arena, uint64_t seq, pd_event_t* out_event);

int32_t     pd_trace_export(pd_arena_t* arena, const char* path);
int32_t     pd_trace_verify_arena(pd_arena_t* arena, pd_verify_report_t* out_report);
int32_t     pd_trace_verify_file(const char* path, pd_verify_report_t* out_report);
int32_t     pd_trace_replay_file(
    const char* path,
    uint64_t* out_replayed_events,
    uint64_t* out_final_state_hash,
    pd_verify_report_t* out_report
);
uint32_t    pd_crc32c(const void* data, uint64_t len);
uint64_t    pd_prng_next(uint64_t* state);
const char* pd_strerror(int32_t err);

typedef struct pd_fast_msg {
    uint32_t slot_id;
    uint32_t generation;
    uint64_t seq;
    uint64_t meta;
} pd_fast_msg_t;

typedef struct pd_fast_ring pd_fast_ring_t;
typedef struct pd_notifier pd_notifier_t;

uint32_t        pd_crc32c_fast(const void* data, uint64_t len);
uint64_t        pd_page_crc_count(uint64_t len);
int32_t         pd_page_crc_compute(
    const void* data,
    uint64_t len,
    uint32_t* out_page_crcs,
    uint64_t max_pages,
    uint32_t* out_root_crc
);
int32_t         pd_page_crc_update_range(
    const void* data,
    uint64_t len,
    uint64_t dirty_off,
    uint64_t dirty_len,
    uint32_t* page_crcs,
    uint64_t max_pages,
    uint32_t* out_root_crc
);
int32_t         pd_page_crc_verify(
    const void* data,
    uint64_t len,
    const uint32_t* expected_page_crcs,
    uint64_t max_pages,
    uint64_t* out_first_bad_page
);

uint64_t        pd_fast_ring_bytes(uint32_t capacity);
pd_fast_ring_t* pd_fast_ring_init(void* mem, uint64_t bytes, uint32_t capacity);
pd_fast_ring_t* pd_fast_ring_attach(void* mem, uint64_t bytes);
int32_t         pd_fast_ring_push(pd_fast_ring_t* ring, const pd_fast_msg_t* msg);
int32_t         pd_fast_ring_pop(pd_fast_ring_t* ring, pd_fast_msg_t* out_msg);
pd_notifier_t*  pd_notifier_create(void);
pd_notifier_t*  pd_notifier_from_fd(int fd);
int             pd_notifier_fd(const pd_notifier_t* notifier);
int32_t         pd_notifier_wake(pd_notifier_t* notifier, pd_fast_ring_t* ring);
int32_t         pd_notifier_wait(pd_notifier_t* notifier, pd_fast_ring_t* ring, int timeout_ms);
void            pd_notifier_close(pd_notifier_t* notifier);
"""

ffi = FFI()
ffi.cdef(CDEF)


class Status(IntEnum):
    """Status codes matching pd_status_t in include/polydet.h."""

    OK = 0
    ERR_INVALID = -1
    ERR_NOMEM = -2
    ERR_NOENT = -3
    ERR_EXISTS = -4
    ERR_BUSY = -5
    ERR_EMPTY = -6
    ERR_CORRUPT = -7
    ERR_CAUSAL = -8
    ERR_STALE_GEN = -9
    ERR_IO = -10
    ERR_OVERFLOW = -11


class PolyDetError(Exception):
    """Base exception for all PolyDet status errors."""

    status: int = Status.ERR_INVALID

    def __init__(self, status: int, message: str | None = None) -> None:
        self.status = int(status)
        self.code = self.status
        self.detail = message
        text = message if message else f"PolyDet error ({self.status})"
        super().__init__(text)


class InvalidArgumentError(PolyDetError):
    """Raised on PD_ERR_INVALID (-1)."""


class OutOfMemoryError(PolyDetError):
    """Raised on PD_ERR_NOMEM (-2)."""


class NotFoundError(PolyDetError):
    """Raised on PD_ERR_NOENT (-3)."""


class AlreadyExistsError(PolyDetError):
    """Raised on PD_ERR_EXISTS (-4)."""


class BusyError(PolyDetError):
    """Raised on PD_ERR_BUSY (-5)."""


class ArenaEmptyError(PolyDetError):
    """Raised on PD_ERR_EMPTY (-6)."""


class CorruptDataError(PolyDetError):
    """Raised on PD_ERR_CORRUPT (-7)."""


class CausalOrderError(PolyDetError):
    """Raised on PD_ERR_CAUSAL (-8)."""


class StaleGenerationError(PolyDetError):
    """Raised on PD_ERR_STALE_GEN (-9)."""


class PolyDetIOError(PolyDetError):
    """Raised on PD_ERR_IO (-10)."""


class PolyDetOverflowError(PolyDetError):
    """Raised on PD_ERR_OVERFLOW (-11)."""


ERROR_MAP: dict[int, type[PolyDetError]] = {
    Status.ERR_INVALID: InvalidArgumentError,
    Status.ERR_NOMEM: OutOfMemoryError,
    Status.ERR_NOENT: NotFoundError,
    Status.ERR_EXISTS: AlreadyExistsError,
    Status.ERR_BUSY: BusyError,
    Status.ERR_EMPTY: ArenaEmptyError,
    Status.ERR_CORRUPT: CorruptDataError,
    Status.ERR_CAUSAL: CausalOrderError,
    Status.ERR_STALE_GEN: StaleGenerationError,
    Status.ERR_IO: PolyDetIOError,
    Status.ERR_OVERFLOW: PolyDetOverflowError,
}

_LIB_LOCK = threading.Lock()
_CACHED_PATH: Path | None = None
_CACHED_LIB: Any = None


def default_library_path() -> Path:
    """Return the default `<repo_root>/build/libpolydet.so` path."""
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "build" / "libpolydet.so"


def package_library_path() -> Path:
    """Return the packaged `libpolydet.so` path inside the polydet package directory."""
    return Path(__file__).resolve().parent / "libpolydet.so"


def resolve_library_path(explicit_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve libpolydet.so search order: explicit_path -> POLYDET_LIB -> package dir -> <repo_root>/build/libpolydet.so."""
    if explicit_path is not None:
        return Path(os.fspath(explicit_path)).expanduser().resolve()

    env_val = os.environ.get("POLYDET_LIB", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    pkg_lib = package_library_path()
    if pkg_lib.is_file():
        return pkg_lib

    return default_library_path()


def load_lib(explicit_path: str | os.PathLike[str] | None = None) -> Any:
    """Load libpolydet.so via CFFI dlopen with explicit caching."""
    global _CACHED_PATH, _CACHED_LIB

    target = resolve_library_path(explicit_path)
    with _LIB_LOCK:
        if _CACHED_LIB is not None and _CACHED_PATH == target:
            return _CACHED_LIB

        if not target.is_file():
            env_val = os.environ.get("POLYDET_LIB", "").strip()
            checked = (
                f"POLYDET_LIB={env_val!r} -> {target}"
                if env_val and explicit_path is None
                else str(target)
            )
            raise FileNotFoundError(
                f"PolyDet shared library not found at {checked}. "
                f"Build libpolydet.so or set POLYDET_LIB."
            )

        loaded = ffi.dlopen(str(target))
        _CACHED_PATH = target
        _CACHED_LIB = loaded
        return loaded


def get_lib() -> Any:
    """Return the loaded CFFI library handle, loading on first use."""
    return load_lib()


def strerror(status: int) -> str:
    """Resolve human-readable status message via pd_strerror when library is loaded."""
    if _CACHED_LIB is not None:
        try:
            raw = _CACHED_LIB.pd_strerror(int(status))
            if raw != ffi.NULL:
                return ffi.string(raw).decode("utf-8", errors="replace")
        except Exception:
            pass
    try:
        return Status(int(status)).name
    except ValueError:
        return f"PD_STATUS_{int(status)}"


def check_status(status: int, context: str = "") -> int:
    """Raise a mapped PolyDetError subclass if status < 0, otherwise return status."""
    code = int(status)
    if code >= 0:
        return code

    exc_cls = ERROR_MAP.get(code, PolyDetError)
    c_msg = strerror(code)
    if context:
        msg = f"{context}: {c_msg} (status={code})"
    else:
        msg = f"{c_msg} (status={code})"
    raise exc_cls(code, msg)


def __getattr__(name: str) -> Any:
    if name == "lib":
        return get_lib()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Fast SSE4.2+PCLMUL CRC32C, page-granular CRC tracking, lock-free SPSC ring, and eventfd notifier."""

from __future__ import annotations

import mmap
import threading
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._ffi import (
    PD_CRC_PAGE_SIZE,
    PD_FAST_RING_MAGIC,
    PD_FAST_RING_MIN_CAP,
    CorruptDataError,
    InvalidArgumentError,
    PolyDetError,
    PolyDetIOError,
    Status,
    check_status,
    ffi,
    get_lib,
)

_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1


def _validate_uint(name: str, val: int, limit: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise InvalidArgumentError(Status.ERR_INVALID, f"{name} must be an integer")
    if val < 0 or val > limit:
        raise InvalidArgumentError(Status.ERR_INVALID, f"{name} out of range: {val}")
    return val


def crc32c_fast(data: bytes | bytearray | memoryview | np.ndarray) -> int:
    """Compute hardware-accelerated 3-lane CRC32C over a contiguous buffer."""
    lib = get_lib()
    mv = memoryview(data)
    buf: Any = None
    try:
        nbytes = mv.nbytes
        if nbytes == 0:
            return int(lib.pd_crc32c_fast(ffi.NULL, 0))
        if not mv.c_contiguous:
            raise InvalidArgumentError(Status.ERR_INVALID, "data buffer must be C-contiguous")
        buf = ffi.from_buffer(mv)
        return int(lib.pd_crc32c_fast(buf, nbytes))
    finally:
        buf = None
        mv.release()


def page_crc_count(length: int) -> int:
    """Return the number of 4 KiB pages needed to cover `length` bytes."""
    nbytes = _validate_uint("length", length, _U64_MAX)
    return int(get_lib().pd_page_crc_count(nbytes))


class PageCRCTracker:
    """Incremental 4 KiB page-granular CRC32C tracker and root digest maintainer."""

    def __init__(self, data: bytes | bytearray | memoryview | np.ndarray | Any) -> None:
        self._lib = get_lib()
        self._owner_ref: Any = None
        if hasattr(data, "as_numpy") and callable(data.as_numpy):
            arr = data.as_numpy(writable=False)
            self._owner_ref = arr
            self._mv: memoryview | None = memoryview(arr)
        else:
            self._owner_ref = data
            self._mv = memoryview(data)

        if self._mv.nbytes > 0 and not self._mv.c_contiguous:
            self._mv.release()
            self._mv = None
            raise InvalidArgumentError(Status.ERR_INVALID, "PageCRCTracker requires C-contiguous memory")

        self._nbytes = int(self._mv.nbytes)
        self._cbuf: Any = ffi.from_buffer(self._mv) if self._nbytes > 0 else ffi.NULL
        self._page_count = int(self._lib.pd_page_crc_count(self._nbytes))
        self._pages = np.zeros(self._page_count, dtype=np.uint32)
        self._pages_ptr: Any = (
            ffi.from_buffer("uint32_t *", self._pages)
            if self._page_count > 0
            else ffi.cast("uint32_t *", ffi.NULL)
        )
        self._root_out = ffi.new("uint32_t *")
        self._bad_page_out = ffi.new("uint64_t *")
        self._root_crc = 0

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def page_count(self) -> int:
        return self._page_count

    @property
    def root_crc(self) -> int:
        return self._root_crc

    @property
    def page_crcs(self) -> np.ndarray:
        """Read-only NumPy view of per-page uint32 CRC32C digests."""
        view = self._pages.view()
        view.flags.writeable = False
        return view

    def _ensure_open(self) -> None:
        if self._mv is None:
            raise InvalidArgumentError(Status.ERR_INVALID, "PageCRCTracker is closed")

    def compute(self) -> int:
        """Compute CRCs for all 4 KiB pages and return the updated root CRC32C."""
        self._ensure_open()
        rc = self._lib.pd_page_crc_compute(
            self._cbuf,
            self._nbytes,
            self._pages_ptr,
            self._page_count,
            self._root_out,
        )
        check_status(rc, "pd_page_crc_compute")
        self._root_crc = int(self._root_out[0])
        return self._root_crc

    def update_range(self, dirty_off: int, dirty_len: int) -> int:
        """Recompute only pages touched by [dirty_off, dirty_off + dirty_len) and update root CRC."""
        self._ensure_open()
        off = _validate_uint("dirty_off", dirty_off, _U64_MAX)
        length = _validate_uint("dirty_len", dirty_len, _U64_MAX)
        rc = self._lib.pd_page_crc_update_range(
            self._cbuf,
            self._nbytes,
            off,
            length,
            self._pages_ptr,
            self._page_count,
            self._root_out,
        )
        check_status(rc, "pd_page_crc_update_range")
        self._root_crc = int(self._root_out[0])
        return self._root_crc

    def verify(self, *, raise_on_error: bool = True) -> tuple[bool, int | None]:
        """Verify live bytes against tracked per-page CRCs."""
        self._ensure_open()
        self._bad_page_out[0] = 0
        rc = int(
            self._lib.pd_page_crc_verify(
                self._cbuf,
                self._nbytes,
                self._pages_ptr,
                self._page_count,
                self._bad_page_out,
            )
        )
        if rc == Status.OK:
            return (True, None)
        if rc == Status.ERR_CORRUPT:
            bad_page = int(self._bad_page_out[0])
            if raise_on_error:
                raise CorruptDataError(
                    Status.ERR_CORRUPT,
                    f"Page CRC mismatch at page {bad_page}",
                )
            return (False, bad_page)
        check_status(rc, "pd_page_crc_verify")
        return (False, None)

    def close(self) -> None:
        self._cbuf = None
        self._pages_ptr = None
        if self._mv is not None:
            self._mv.release()
            self._mv = None
        self._owner_ref = None

    def __enter__(self) -> PageCRCTracker:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class FastMsg:
    """24-byte lock-free SPSC notification message matching `pd_fast_msg_t`."""

    slot_id: int
    generation: int
    seq: int = 0
    meta: int = 0


class FastRing:
    """Wait-free cache-line-aligned SPSC descriptor ring (`pd_fast_ring_t`)."""

    @staticmethod
    def bytes_for(capacity: int) -> int:
        cap = _validate_uint("capacity", capacity, _U32_MAX)
        nbytes = int(get_lib().pd_fast_ring_bytes(cap))
        if nbytes == 0:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"invalid FastRing capacity {cap} (must be power of two >= {PD_FAST_RING_MIN_CAP})",
            )
        return nbytes

    def __init__(
        self,
        mem: bytearray | memoryview | mmap.mmap | np.ndarray | Any,
        *,
        capacity: int | None = None,
        attach: bool = False,
        byte_offset: int = 0,
    ) -> None:
        self._lib = get_lib()
        self._closed = False
        self._owner_ref: Any = None
        self._cbuf: Any = None
        self._ring_ptr: Any = ffi.NULL
        self._mv_stack: list[memoryview] = []

        if hasattr(mem, "as_numpy") and callable(mem.as_numpy):
            arr = mem.as_numpy(writable=True)
            self._owner_ref = arr
            base_mv = memoryview(arr)
        else:
            self._owner_ref = mem
            base_mv = memoryview(mem)
        self._mv_stack.append(base_mv)

        off = _validate_uint("byte_offset", byte_offset, _U64_MAX)
        try:
            flat_mv = base_mv.cast("B")
        except Exception as exc:
            self.close()
            raise InvalidArgumentError(Status.ERR_INVALID, f"FastRing backing memory must be byte-viewable: {exc}") from exc
        if flat_mv is not base_mv:
            self._mv_stack.append(flat_mv)

        if flat_mv.readonly:
            self.close()
            raise InvalidArgumentError(Status.ERR_INVALID, "FastRing backing memory must be writable")
        if off > flat_mv.nbytes:
            self.close()
            raise InvalidArgumentError(Status.ERR_INVALID, f"byte_offset {off} exceeds buffer size {flat_mv.nbytes}")

        active_mv = flat_mv[off:] if off > 0 else flat_mv
        if active_mv is not flat_mv:
            self._mv_stack.append(active_mv)

        nbytes = active_mv.nbytes
        if nbytes == 0:
            self.close()
            raise InvalidArgumentError(Status.ERR_INVALID, "FastRing backing memory is empty")

        self._cbuf = ffi.from_buffer(active_mv)
        if attach:
            if capacity is not None:
                self.close()
                raise InvalidArgumentError(Status.ERR_INVALID, "capacity must be omitted when attach=True")
            ring_ptr = self._lib.pd_fast_ring_attach(self._cbuf, nbytes)
            if ring_ptr == ffi.NULL:
                self.close()
                raise InvalidArgumentError(Status.ERR_INVALID, "pd_fast_ring_attach failed (alignment/magic/bounds)")
        else:
            if capacity is None:
                self.close()
                raise InvalidArgumentError(Status.ERR_INVALID, "capacity is required when attach=False")
            cap = _validate_uint("capacity", capacity, _U32_MAX)
            ring_ptr = self._lib.pd_fast_ring_init(self._cbuf, nbytes, cap)
            if ring_ptr == ffi.NULL:
                self.close()
                raise InvalidArgumentError(
                    Status.ERR_INVALID,
                    f"pd_fast_ring_init failed (capacity={cap}, bytes={nbytes}; check 64B alignment)",
                )

        self._ring_ptr = ring_ptr
        self._tx_msg = ffi.new("pd_fast_msg_t *")
        self._rx_msg = ffi.new("pd_fast_msg_t *")

    @classmethod
    def init(
        cls,
        mem: Any,
        capacity: int,
        *,
        byte_offset: int = 0,
    ) -> FastRing:
        """Initialize a new SPSC FastRing in `mem` at `byte_offset`."""
        return cls(mem, capacity=capacity, attach=False, byte_offset=byte_offset)

    @classmethod
    def attach(cls, mem: Any, *, byte_offset: int = 0) -> FastRing:
        """Attach to an already-initialized SPSC FastRing in `mem` at `byte_offset`."""
        return cls(mem, attach=True, byte_offset=byte_offset)

    @property
    def is_closed(self) -> bool:
        return self._closed or self._ring_ptr == ffi.NULL

    @property
    def _ptr(self) -> Any:
        if self._closed or self._ring_ptr == ffi.NULL:
            raise InvalidArgumentError(Status.ERR_INVALID, "FastRing is closed")
        return self._ring_ptr

    def push(
        self,
        slot_id: int | FastMsg,
        generation: int = 0,
        seq: int = 0,
        meta: int = 0,
    ) -> None:
        """Enqueue a descriptor notification, raising PolyDetOverflowError if full."""
        if not self.try_push(slot_id, generation, seq, meta):
            check_status(Status.ERR_OVERFLOW, "pd_fast_ring_push")

    def try_push(
        self,
        slot_id: int | FastMsg,
        generation: int = 0,
        seq: int = 0,
        meta: int = 0,
    ) -> bool:
        """Try to enqueue a descriptor notification; return False if ring is full."""
        ring = self._ptr
        msg = self._tx_msg
        if isinstance(slot_id, FastMsg):
            msg.slot_id = _validate_uint("slot_id", slot_id.slot_id, _U32_MAX)
            msg.generation = _validate_uint("generation", slot_id.generation, _U32_MAX)
            msg.seq = _validate_uint("seq", slot_id.seq, _U64_MAX)
            msg.meta = _validate_uint("meta", slot_id.meta, _U64_MAX)
        else:
            msg.slot_id = _validate_uint("slot_id", slot_id, _U32_MAX)
            msg.generation = _validate_uint("generation", generation, _U32_MAX)
            msg.seq = _validate_uint("seq", seq, _U64_MAX)
            msg.meta = _validate_uint("meta", meta, _U64_MAX)

        rc = int(self._lib.pd_fast_ring_push(ring, msg))
        if rc == Status.OK:
            return True
        if rc in (Status.ERR_OVERFLOW, Status.ERR_BUSY):
            return False
        check_status(rc, "pd_fast_ring_push")
        return False

    def pop(self) -> FastMsg:
        """Pop next message, raising ArenaEmptyError if empty."""
        msg = self.try_pop()
        if msg is None:
            check_status(Status.ERR_EMPTY, "pd_fast_ring_pop")
            raise AssertionError("unreachable")
        return msg

    def try_pop(self) -> FastMsg | None:
        """Pop next message or return None if empty."""
        tup = self.try_pop_tuple()
        if tup is None:
            return None
        return FastMsg(slot_id=tup[0], generation=tup[1], seq=tup[2], meta=tup[3])

    def try_pop_tuple(self) -> tuple[int, int, int, int] | None:
        """Low-overhead pop returning `(slot_id, generation, seq, meta)` or None."""
        ring = self._ptr
        out = self._rx_msg
        rc = int(self._lib.pd_fast_ring_pop(ring, out))
        if rc == Status.OK:
            return (int(out.slot_id), int(out.generation), int(out.seq), int(out.meta))
        if rc == Status.ERR_EMPTY:
            return None
        check_status(rc, "pd_fast_ring_pop")
        return None

    def close(self) -> None:
        self._closed = True
        self._ring_ptr = ffi.NULL
        self._cbuf = None
        while self._mv_stack:
            mv = self._mv_stack.pop()
            try:
                mv.release()
            except BufferError:
                pass
        self._owner_ref = None

    def __enter__(self) -> FastRing:
        _ = self._ptr
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _finalize_notifier(state: list[Any], lib: Any) -> None:
    ptr = state[0]
    if ptr is not None and ptr != ffi.NULL:
        state[0] = None
        lib.pd_notifier_close(ptr)


class Notifier:
    """Coalesced Linux eventfd wake/wait primitive paired with FastRing."""

    def __init__(self, ptr: Any) -> None:
        if ptr is None or ptr == ffi.NULL:
            raise PolyDetIOError(Status.ERR_IO, "pd_notifier pointer is NULL")
        self._lib = get_lib()
        self._lock = threading.Lock()
        self._state: list[Any] = [ptr]
        self._finalizer = weakref.finalize(self, _finalize_notifier, self._state, self._lib)

    @classmethod
    def create(cls) -> Notifier:
        """Allocate a new non-blocking eventfd notifier."""
        ptr = get_lib().pd_notifier_create()
        if ptr == ffi.NULL:
            raise PolyDetIOError(Status.ERR_IO, "pd_notifier_create failed")
        return cls(ptr)

    @classmethod
    def from_fd(cls, fd: int) -> Notifier:
        """Attach a Notifier around an inherited eventfd without taking fd ownership."""
        if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0 or fd > _I32_MAX:
            raise InvalidArgumentError(Status.ERR_INVALID, f"invalid fd: {fd!r}")
        ptr = get_lib().pd_notifier_from_fd(fd)
        if ptr == ffi.NULL:
            raise PolyDetIOError(Status.ERR_IO, f"pd_notifier_from_fd({fd}) failed")
        return cls(ptr)

    @property
    def is_closed(self) -> bool:
        return self._state[0] is None

    def _ptr(self) -> Any:
        ptr = self._state[0]
        if ptr is None or ptr == ffi.NULL:
            raise InvalidArgumentError(Status.ERR_INVALID, "Notifier is closed")
        return ptr

    @property
    def fd(self) -> int:
        raw_fd = int(self._lib.pd_notifier_fd(self._ptr()))
        if raw_fd < 0:
            raise InvalidArgumentError(Status.ERR_INVALID, "Notifier has invalid descriptor")
        return raw_fd

    def fileno(self) -> int:
        """Return underlying eventfd number for `selectors` / `poll` integration."""
        return self.fd

    def wake(self, ring: FastRing) -> None:
        """Signal consumer via eventfd only if it registered a pending wait."""
        rc = int(self._lib.pd_notifier_wake(self._ptr(), ring._ptr))
        if rc != Status.OK:
            check_status(rc, "pd_notifier_wake")

    def wait(self, ring: FastRing, timeout_ms: int = -1) -> bool:
        """Sleep until ring has items (`True`) or `timeout_ms` expires (`False`)."""
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
            raise InvalidArgumentError(Status.ERR_INVALID, "timeout_ms must be an integer")
        if timeout_ms < _I32_MIN or timeout_ms > _I32_MAX:
            raise InvalidArgumentError(Status.ERR_INVALID, f"timeout_ms out of int32 range: {timeout_ms}")
        rc = int(self._lib.pd_notifier_wait(self._ptr(), ring._ptr, timeout_ms))
        if rc == Status.OK:
            return True
        if rc == Status.ERR_EMPTY:
            return False
        check_status(rc, "pd_notifier_wait")
        return False

    def close(self) -> None:
        ptr = None
        with self._lock:
            if self._state[0] is not None:
                ptr = self._state[0]
                self._state[0] = None
        if ptr is not None and ptr != ffi.NULL:
            self._lib.pd_notifier_close(ptr)
        if self._finalizer.alive:
            self._finalizer.detach()

    def __enter__(self) -> Notifier:
        _ = self._ptr()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "PD_CRC_PAGE_SIZE",
    "PD_FAST_RING_MAGIC",
    "PD_FAST_RING_MIN_CAP",
    "FastMsg",
    "FastRing",
    "Notifier",
    "PageCRCTracker",
    "crc32c_fast",
    "page_crc_count",
]

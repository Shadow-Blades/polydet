"""High-level zero-copy Arena, BufferHandle, and event log primitives."""

from __future__ import annotations

import math
import os
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

from ._ffi import (
    PD_MAX_DIMS,
    InvalidArgumentError,
    PolyDetError,
    StaleGenerationError,
    Status,
    check_status,
    ffi,
    get_lib,
)


class DType(IntEnum):
    """Buffer element types matching pd_dtype_t in include/polydet.h."""

    BYTES = 0
    UINT8 = 1
    INT32 = 2
    INT64 = 3
    FLOAT32 = 4
    FLOAT64 = 5

    @property
    def itemsize(self) -> int:
        return _DTYPE_ITEMSIZE[self]

    def to_numpy(self) -> np.dtype:
        return np.dtype(_DTYPE_TO_NP[self])

    @classmethod
    def from_numpy(cls, dtype: DType | np.dtype | type | str) -> DType:
        if isinstance(dtype, cls):
            return dtype
        dt = np.dtype(dtype)
        if not dt.isnative:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Non-native byteorder dtype {dt!r} is not supported in zero-copy arena",
            )
        mapped = _NP_TYPE_TO_DTYPE.get(dt.type)
        if mapped is None:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Unsupported NumPy dtype {dt!r}; supported: uint8, int32, int64, float32, float64",
            )
        return mapped


_DTYPE_TO_NP: dict[DType, Any] = {
    DType.BYTES: np.uint8,
    DType.UINT8: np.uint8,
    DType.INT32: np.int32,
    DType.INT64: np.int64,
    DType.FLOAT32: np.float32,
    DType.FLOAT64: np.float64,
}

_DTYPE_ITEMSIZE: dict[DType, int] = {
    DType.BYTES: 1,
    DType.UINT8: 1,
    DType.INT32: 4,
    DType.INT64: 8,
    DType.FLOAT32: 4,
    DType.FLOAT64: 8,
}

_NP_TYPE_TO_DTYPE: dict[Any, DType] = {
    np.uint8: DType.UINT8,
    np.int32: DType.INT32,
    np.int64: DType.INT64,
    np.float32: DType.FLOAT32,
    np.float64: DType.FLOAT64,
}


class Runtime(IntEnum):
    """Runtime identifiers matching pd_runtime_t in include/polydet.h."""

    C = 1
    PYTHON = 2
    RUBY = 3
    GO = 4
    R = 5


class Op(IntEnum):
    """Event operations matching pd_op_t in include/polydet.h."""

    ARENA_INIT = 1
    BUF_ALLOC = 2
    BUF_PUBLISH = 3
    BUF_CONSUME = 4
    BUF_RELEASE = 5
    CUSTOM = 6
    CHECKPOINT = 7


class SlotState(IntEnum):
    """Buffer slot lifecycle states matching pd_slot_state_t in include/polydet.h."""

    FREE = 0
    ALLOCATED = 1
    PUBLISHED = 2


def _safe_enum(enum_cls: type[IntEnum], value: int) -> Any:
    try:
        return enum_cls(value)
    except ValueError:
        return int(value)


def _encode_cstr(value: str | bytes | os.PathLike[str]) -> bytes:
    if isinstance(value, bytes):
        return value
    return os.fspath(value).encode("utf-8")


def _unpack_buf(buf: BufferHandle | tuple[int, int]) -> tuple[int, int]:
    if isinstance(buf, BufferHandle):
        return (buf.slot_id, buf.generation)
    if isinstance(buf, tuple) and len(buf) == 2:
        return (int(buf[0]), int(buf[1]))
    raise InvalidArgumentError(
        Status.ERR_INVALID,
        "Expected a BufferHandle or (slot_id, generation) tuple",
    )


def _encode_meta(meta: Sequence[int] | None) -> Any:
    if meta is None:
        return ffi.new("uint64_t[2]", [0, 0])
    if len(meta) != 2:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"meta must have exactly 2 elements, got {len(meta)}",
        )
    return ffi.new("uint64_t[2]", [int(meta[0]), int(meta[1])])


@dataclass(frozen=True)
class BufDesc:
    """Snapshot of a buffer descriptor (pd_buf_desc_t)."""

    slot_id: int
    generation: int
    state: SlotState | int
    refcount: int
    dtype: DType | int
    ndim: int
    owner_actor_id: int
    crc32c: int
    offset: int
    size: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]

    @classmethod
    def from_cdata(cls, c_desc: Any) -> BufDesc:
        ndim = int(c_desc.ndim)
        used_dims = min(ndim, PD_MAX_DIMS)
        return cls(
            slot_id=int(c_desc.slot_id),
            generation=int(c_desc.generation),
            state=_safe_enum(SlotState, int(c_desc.state)),
            refcount=int(c_desc.refcount),
            dtype=_safe_enum(DType, int(c_desc.dtype)),
            ndim=ndim,
            owner_actor_id=int(c_desc.owner_actor_id),
            crc32c=int(c_desc.crc32c),
            offset=int(c_desc.offset),
            size=int(c_desc.size),
            shape=tuple(int(c_desc.shape[i]) for i in range(used_dims)),
            strides=tuple(int(c_desc.strides[i]) for i in range(used_dims)),
        )


@dataclass(frozen=True)
class Event:
    """Deterministic log event (pd_event_t)."""

    seq: int
    lamport_ts: int
    prev_causal_seq: int
    meta: tuple[int, int]
    actor_id: int
    runtime: Runtime | int
    op: Op | int
    slot_id: int
    generation: int
    payload_crc32c: int
    payload_bytes: int
    tag: str
    state_hash: int

    @classmethod
    def from_cdata(cls, c_ev: Any) -> Event:
        tag_bytes = ffi.string(c_ev.tag, 32)
        return cls(
            seq=int(c_ev.seq),
            lamport_ts=int(c_ev.lamport_ts),
            prev_causal_seq=int(c_ev.prev_causal_seq),
            meta=(int(c_ev.meta[0]), int(c_ev.meta[1])),
            actor_id=int(c_ev.actor_id),
            runtime=_safe_enum(Runtime, int(c_ev.runtime)),
            op=_safe_enum(Op, int(c_ev.op)),
            slot_id=int(c_ev.slot_id),
            generation=int(c_ev.generation),
            payload_crc32c=int(c_ev.payload_crc32c),
            payload_bytes=int(c_ev.payload_bytes),
            tag=tag_bytes.decode("utf-8", errors="replace"),
            state_hash=int(c_ev.state_hash),
        )


@dataclass(frozen=True)
class ArenaStats:
    """Arena statistics snapshot (pd_arena_stats_t)."""

    arena_bytes: int
    data_capacity: int
    data_used: int
    free_bytes: int
    total_slots: int
    active_slots: int
    ring_capacity: int
    reserved: int
    total_events: int
    current_lamport_ts: int
    seed: int
    state_hash: int

    @classmethod
    def from_cdata(cls, c_stats: Any) -> ArenaStats:
        return cls(
            arena_bytes=int(c_stats.arena_bytes),
            data_capacity=int(c_stats.data_capacity),
            data_used=int(c_stats.data_used),
            free_bytes=int(c_stats.free_bytes),
            total_slots=int(c_stats.total_slots),
            active_slots=int(c_stats.active_slots),
            ring_capacity=int(c_stats.ring_capacity),
            reserved=int(c_stats.reserved),
            total_events=int(c_stats.total_events),
            current_lamport_ts=int(c_stats.current_lamport_ts),
            seed=int(c_stats.seed),
            state_hash=int(c_stats.state_hash),
        )


_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1


def crc32c(data: bytes | bytearray | memoryview | np.ndarray) -> int:
    """Compute CRC32C checksum using libpolydet."""
    lib = get_lib()
    buf = ffi.from_buffer(data)
    return int(lib.pd_crc32c(buf, len(buf)))


class _ArenaLease:
    """Reference-counted ownership lease for a mapped pd_arena_t* pointer."""

    def __init__(self, ptr: Any | None, close_fn: Callable[[Any], None]) -> None:
        self._ptr: Any | None = ptr
        self._close_fn = close_fn
        self._closed_logical = ptr is None
        self._live_views = 0
        self._lock = threading.Lock()

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed_logical or self._ptr is None

    def ensure_open(self) -> Any:
        with self._lock:
            if self._closed_logical or self._ptr is None:
                raise PolyDetError(Status.ERR_INVALID, "Arena is closed")
            return self._ptr

    def acquire_view(self) -> Any:
        with self._lock:
            if self._closed_logical or self._ptr is None:
                raise PolyDetError(Status.ERR_INVALID, "Arena is closed")
            self._live_views += 1
            return self._ptr

    def release_view(self) -> None:
        ptr_to_close: Any | None = None
        with self._lock:
            if self._live_views > 0:
                self._live_views -= 1
            if self._closed_logical and self._live_views == 0 and self._ptr is not None:
                ptr_to_close = self._ptr
                self._ptr = None
        if ptr_to_close is not None:
            self._close_fn(ptr_to_close)

    def close_logical(self) -> None:
        ptr_to_close: Any | None = None
        with self._lock:
            if self._closed_logical:
                return
            self._closed_logical = True
            if self._live_views == 0 and self._ptr is not None:
                ptr_to_close = self._ptr
                self._ptr = None
        if ptr_to_close is not None:
            self._close_fn(ptr_to_close)


class _ArenaNDArray(np.ndarray):
    """NumPy ndarray view that keeps the backing PolyDet arena lease alive."""

    _arena_lease: _ArenaLease | None = None

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self._arena_lease = getattr(obj, "_arena_lease", None)


class BufferHandle:
    """Zero-copy handle to an allocated or opened shared-memory buffer slot."""

    def __init__(
        self,
        arena: Arena,
        slot_id: int,
        generation: int,
        dtype: DType | int,
        ndim: int,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        size: int,
        owner_actor_id: int = 0,
    ) -> None:
        self._arena = arena
        self.slot_id = int(slot_id)
        self.generation = int(generation)
        self.dtype = _safe_enum(DType, int(dtype))
        self.ndim = int(ndim)
        self.shape = tuple(int(s) for s in shape)
        self.strides = tuple(int(s) for s in strides)
        self.size = int(size)
        self.owner_actor_id = int(owner_actor_id)

    def __repr__(self) -> str:
        return (
            f"BufferHandle(slot_id={self.slot_id}, generation={self.generation}, "
            f"dtype={self.dtype!r}, shape={self.shape}, size={self.size})"
        )

    def _resolve_ptr(self, arena_ptr: Any | None = None) -> tuple[Any, int]:
        if arena_ptr is None:
            arena_ptr = self._arena._ensure_open()
        lib = get_lib()
        c_size = ffi.new("uint64_t*")
        data_ptr = lib.pd_buf_data_ptr(arena_ptr, self.slot_id, self.generation, c_size)
        if data_ptr == ffi.NULL:
            c_desc = ffi.new("pd_buf_desc_t*")
            rc = lib.pd_buf_info(arena_ptr, self.slot_id, c_desc)
            if rc < 0:
                check_status(rc, f"pd_buf_info(slot={self.slot_id})")
            if c_desc.state == SlotState.FREE or c_desc.generation != self.generation:
                raise StaleGenerationError(
                    Status.ERR_STALE_GEN,
                    f"Buffer slot {self.slot_id} generation mismatch "
                    f"(expected {self.generation}, actual {c_desc.generation}, state={c_desc.state})",
                )
            if int(c_desc.size) == 0 and self.size == 0:
                return (ffi.NULL, 0)
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Failed to resolve data pointer for slot {self.slot_id} gen {self.generation}",
            )
        return (data_ptr, int(c_size[0]))

    @property
    def data_address(self) -> int:
        """Virtual address of the underlying shared-memory buffer payload."""
        data_ptr, _ = self._resolve_ptr()
        if data_ptr == ffi.NULL:
            return 0
        return int(ffi.cast("uintptr_t", data_ptr))

    def as_memoryview(self) -> memoryview:
        """Return a writable zero-copy 1-D byte memoryview directly over pd_buf_data_ptr."""
        lease = self._arena._lease
        arena_ptr = lease.acquire_view()
        adopted = False
        try:
            data_ptr, actual_size = self._resolve_ptr(arena_ptr)
            if actual_size == 0 and data_ptr == ffi.NULL:
                return memoryview(bytearray(0))
            cbuf = ffi.buffer(data_ptr, actual_size)
            mv = memoryview(cbuf)
            # Attach finalizer to cbuf so memoryview slices/frombuffer views also keep the mapping alive.
            weakref.finalize(cbuf, lease.release_view)
            adopted = True
            return mv
        finally:
            if not adopted:
                lease.release_view()

    def as_numpy(self) -> np.ndarray:
        """Return a writable zero-copy numpy.ndarray view directly over pd_buf_data_ptr."""
        dtype_enum = self.dtype if isinstance(self.dtype, DType) else DType(int(self.dtype))
        np_dt = dtype_enum.to_numpy()
        lease = self._arena._lease
        arena_ptr = lease.acquire_view()
        adopted = False
        try:
            data_ptr, actual_size = self._resolve_ptr(arena_ptr)
            if actual_size == 0 and data_ptr == ffi.NULL:
                if self.ndim > 0:
                    return np.empty(self.shape[: self.ndim], dtype=np_dt)
                return np.empty((0,), dtype=np_dt)

            if self.ndim == 0 and dtype_enum not in (DType.BYTES, DType.UINT8):
                if actual_size % np_dt.itemsize != 0:
                    raise InvalidArgumentError(
                        Status.ERR_INVALID,
                        f"Buffer byte size {actual_size} is not a multiple of dtype {np_dt} itemsize ({np_dt.itemsize})",
                    )

            cbuf = ffi.buffer(data_ptr, actual_size)
            if self.ndim == 0:
                if dtype_enum in (DType.BYTES, DType.UINT8):
                    arr = _ArenaNDArray((actual_size,), dtype=np.uint8, buffer=cbuf)
                elif actual_size == np_dt.itemsize:
                    arr = _ArenaNDArray((), dtype=np_dt, buffer=cbuf)
                else:
                    arr = _ArenaNDArray(
                        (actual_size // np_dt.itemsize,), dtype=np_dt, buffer=cbuf
                    )
            else:
                shape = self.shape[: self.ndim]
                raw_strides = self.strides[: self.ndim]
                arr = _ArenaNDArray(
                    shape=shape,
                    dtype=np_dt,
                    buffer=cbuf,
                    strides=raw_strides,
                )

            arr._arena_lease = lease
            weakref.finalize(cbuf, lease.release_view)
            adopted = True
            return arr
        finally:
            if not adopted:
                lease.release_view()

    def crc32c(self) -> int:
        """Compute CRC32C directly over the live shared-memory payload."""
        data_ptr, actual_size = self._resolve_ptr()
        if actual_size == 0 and data_ptr == ffi.NULL:
            return int(get_lib().pd_crc32c(ffi.NULL, 0))
        return int(get_lib().pd_crc32c(data_ptr, actual_size))

    def info(self) -> BufDesc:
        """Fetch current descriptor state for this buffer's slot."""
        return self._arena.buf_info(self.slot_id)

    def publish(
        self,
        actor_id: int,
        tag: str = "",
        prev_causal_seq: int = 0,
        meta: tuple[int, int] = (0, 0),
        *,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> tuple[int, int]:
        """Publish this buffer through the owning arena."""
        return self._arena.publish(
            self,
            actor_id=actor_id,
            tag=tag,
            prev_causal_seq=prev_causal_seq,
            meta=meta,
            runtime=runtime,
        )

    def release(
        self,
        actor_id: int,
        prev_causal_seq: int = 0,
        *,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> int:
        """Release this buffer reference through the owning arena."""
        return self._arena.release(
            self,
            actor_id=actor_id,
            prev_causal_seq=prev_causal_seq,
            runtime=runtime,
        )

    def verify_crc(self, expected_crc: int) -> bool:
        """Verify CRC32C of this buffer against expected_crc."""
        return self._arena.verify_crc(self.slot_id, self.generation, expected_crc)


class Arena:
    """Deterministic shared-memory PolyDet arena wrapper."""

    def __init__(self, ptr: Any, name: str | os.PathLike[str] | None = None) -> None:
        valid = ptr is not None and ptr != ffi.NULL
        close_fn = get_lib().pd_arena_close if valid else (lambda _p: None)
        self._lease = _ArenaLease(ptr if valid else None, close_fn)
        self.name = os.fspath(name) if name is not None else None

    @classmethod
    def create(
        cls,
        name: str | os.PathLike[str],
        arena_bytes: int,
        ring_capacity: int = 1024,
        seed: int = 1,
    ) -> Arena:
        """Create and map a new shared-memory PolyDet arena."""
        lib = get_lib()
        c_err = ffi.new("int32_t*")
        c_name = _encode_cstr(name)
        ptr = lib.pd_arena_create(
            c_name,
            int(arena_bytes),
            int(ring_capacity),
            int(seed),
            c_err,
        )
        if ptr == ffi.NULL:
            err = int(c_err[0]) if int(c_err[0]) < 0 else Status.ERR_INVALID
            check_status(err, f"pd_arena_create({name!r})")
        return cls(ptr, name=name)

    @classmethod
    def open(cls, name: str | os.PathLike[str]) -> Arena:
        """Open and map an existing shared-memory PolyDet arena."""
        lib = get_lib()
        c_err = ffi.new("int32_t*")
        c_name = _encode_cstr(name)
        ptr = lib.pd_arena_open(c_name, c_err)
        if ptr == ffi.NULL:
            err = int(c_err[0]) if int(c_err[0]) < 0 else Status.ERR_INVALID
            check_status(err, f"pd_arena_open({name!r})")
        return cls(ptr, name=name)

    @staticmethod
    def unlink(name: str | os.PathLike[str]) -> None:
        """Unlink a named arena or backing file."""
        lib = get_lib()
        rc = lib.pd_arena_unlink(_encode_cstr(name))
        check_status(rc, f"pd_arena_unlink({name!r})")

    @property
    def is_closed(self) -> bool:
        return self._lease.is_closed

    def _ensure_open(self) -> Any:
        return self._lease.ensure_open()

    def close(self) -> None:
        """Unmap and close this arena handle once all live views are released (idempotent)."""
        self._lease.close_logical()

    def __enter__(self) -> Arena:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            lease = getattr(self, "_lease", None)
            if lease is not None:
                lease.close_logical()
        except Exception:
            pass

    def register_actor(
        self,
        actor_id: int,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> None:
        """Register an actor and its runtime in the arena."""
        ptr = self._ensure_open()
        rc = get_lib().pd_arena_register_actor(ptr, int(actor_id), int(runtime))
        check_status(rc, f"pd_arena_register_actor(actor={actor_id})")

    def alloc_bytes(
        self,
        actor_id: int,
        size: int,
        *,
        runtime: Runtime | int = Runtime.PYTHON,
        dtype: DType | int = DType.BYTES,
    ) -> BufferHandle:
        """Allocate a raw byte buffer in shared memory."""
        ptr = self._ensure_open()
        lib = get_lib()
        size_int = int(size)
        if size_int < 0:
            raise InvalidArgumentError(Status.ERR_INVALID, "Buffer size must be non-negative")
        if size_int > _UINT64_MAX:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Buffer size {size_int} exceeds uint64_t range",
            )

        dtype_enum = DType(int(dtype))
        itemsize = dtype_enum.itemsize
        c_shape = ffi.new("int64_t[4]")
        c_strides = ffi.new("int64_t[4]")

        if itemsize == 1 or (size_int % itemsize == 0):
            ndim = 1
            count = size_int // itemsize
            if count > _INT64_MAX:
                raise InvalidArgumentError(
                    Status.ERR_INVALID,
                    f"Buffer element count {count} exceeds int64_t range",
                )
            c_shape[0] = count
            c_strides[0] = itemsize
            shape_tuple: tuple[int, ...] = (count,)
            strides_tuple: tuple[int, ...] = (itemsize,)
            arg_shape = c_shape
            arg_strides = c_strides
        else:
            ndim = 0
            shape_tuple = ()
            strides_tuple = ()
            arg_shape = ffi.NULL
            arg_strides = ffi.NULL

        out_slot = ffi.new("uint32_t*")
        out_gen = ffi.new("uint32_t*")
        rc = lib.pd_buf_alloc(
            ptr,
            int(actor_id),
            int(runtime),
            size_int,
            int(dtype_enum),
            ndim,
            arg_shape,
            arg_strides,
            out_slot,
            out_gen,
        )
        check_status(rc, f"pd_buf_alloc(bytes={size_int})")
        return BufferHandle(
            arena=self,
            slot_id=int(out_slot[0]),
            generation=int(out_gen[0]),
            dtype=dtype_enum,
            ndim=ndim,
            shape=shape_tuple,
            strides=strides_tuple,
            size=size_int,
            owner_actor_id=int(actor_id),
        )

    def alloc_array(
        self,
        actor_id: int,
        shape: Sequence[int] | int,
        dtype: DType | np.dtype | type | str = np.float64,
        *,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> BufferHandle:
        """Allocate a C-contiguous N-dimensional typed array buffer in shared memory."""
        ptr = self._ensure_open()
        lib = get_lib()

        if isinstance(shape, (int, np.integer)):
            shape_tuple = (int(shape),)
        else:
            shape_tuple = tuple(int(d) for d in shape)

        ndim = len(shape_tuple)
        if ndim > PD_MAX_DIMS:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Array ndim={ndim} exceeds PD_MAX_DIMS ({PD_MAX_DIMS})",
            )
        if any(d < 0 for d in shape_tuple):
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Array shape dimensions must be non-negative: {shape_tuple}",
            )
        if any(d > _INT64_MAX for d in shape_tuple):
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Array shape dimensions exceed int64_t range: {shape_tuple}",
            )

        pd_dtype = DType.from_numpy(dtype)
        itemsize = pd_dtype.itemsize
        num_elems = math.prod(shape_tuple) if ndim > 0 else 1
        total_bytes = num_elems * itemsize
        if total_bytes <= 0:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Array shape must have non-zero element count (total_bytes > 0): {shape_tuple}",
            )
        if total_bytes > _UINT64_MAX:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Array total_bytes={total_bytes} exceeds uint64_t range",
            )

        if ndim > 0:
            strides_list = [0] * ndim
            acc = itemsize
            for i in range(ndim - 1, -1, -1):
                if acc > _INT64_MAX:
                    raise InvalidArgumentError(
                        Status.ERR_INVALID,
                        f"Array stride at axis {i} ({acc}) exceeds int64_t range",
                    )
                strides_list[i] = acc
                acc *= shape_tuple[i]
            strides_tuple = tuple(strides_list)
            c_shape = ffi.new("int64_t[4]")
            c_strides = ffi.new("int64_t[4]")
            for i in range(ndim):
                c_shape[i] = shape_tuple[i]
                c_strides[i] = strides_tuple[i]
            arg_shape = c_shape
            arg_strides = c_strides
        else:
            strides_tuple = ()
            arg_shape = ffi.NULL
            arg_strides = ffi.NULL

        out_slot = ffi.new("uint32_t*")
        out_gen = ffi.new("uint32_t*")
        rc = lib.pd_buf_alloc(
            ptr,
            int(actor_id),
            int(runtime),
            total_bytes,
            int(pd_dtype),
            ndim,
            arg_shape,
            arg_strides,
            out_slot,
            out_gen,
        )
        check_status(rc, f"pd_buf_alloc(shape={shape_tuple}, dtype={pd_dtype.name})")
        return BufferHandle(
            arena=self,
            slot_id=int(out_slot[0]),
            generation=int(out_gen[0]),
            dtype=pd_dtype,
            ndim=ndim,
            shape=shape_tuple,
            strides=strides_tuple,
            size=total_bytes,
            owner_actor_id=int(actor_id),
        )

    def open_buffer(
        self,
        slot_id: int,
        generation: int,
        *,
        acquire: bool = True,
    ) -> BufferHandle:
        """Open a buffer handle by (slot_id, generation), optionally incrementing refcount."""
        ptr = self._ensure_open()
        lib = get_lib()
        slot_int = int(slot_id)
        gen_int = int(generation)

        if acquire:
            rc = lib.pd_buf_acquire(ptr, slot_int, gen_int)
            check_status(rc, f"pd_buf_acquire(slot={slot_int}, gen={gen_int})")

        desc = self.buf_info(slot_int)
        if desc.state == SlotState.FREE or desc.generation != gen_int:
            raise StaleGenerationError(
                Status.ERR_STALE_GEN,
                f"Buffer slot {slot_int} generation mismatch "
                f"(expected {gen_int}, actual {desc.generation}, state={desc.state})",
            )

        return BufferHandle(
            arena=self,
            slot_id=desc.slot_id,
            generation=desc.generation,
            dtype=desc.dtype,
            ndim=desc.ndim,
            shape=desc.shape,
            strides=desc.strides,
            size=desc.size,
            owner_actor_id=desc.owner_actor_id,
        )

    def buf_info(self, slot_id: int) -> BufDesc:
        """Inspect descriptor metadata for a buffer slot."""
        ptr = self._ensure_open()
        c_desc = ffi.new("pd_buf_desc_t*")
        rc = get_lib().pd_buf_info(ptr, int(slot_id), c_desc)
        check_status(rc, f"pd_buf_info(slot={slot_id})")
        return BufDesc.from_cdata(c_desc[0])

    def publish(
        self,
        buf: BufferHandle | tuple[int, int],
        actor_id: int,
        tag: str = "",
        prev_causal_seq: int = 0,
        meta: tuple[int, int] = (0, 0),
        *,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> tuple[int, int]:
        """Publish a buffer and append a deterministic causal event. Returns (seq, lamport_ts)."""
        ptr = self._ensure_open()
        slot_id, generation = _unpack_buf(buf)
        c_tag = _encode_cstr(tag) if tag else b""
        c_meta = _encode_meta(meta)
        out_seq = ffi.new("uint64_t*")
        out_lamport = ffi.new("uint64_t*")
        rc = get_lib().pd_publish(
            ptr,
            int(actor_id),
            int(runtime),
            slot_id,
            generation,
            int(prev_causal_seq),
            c_tag,
            c_meta,
            out_seq,
            out_lamport,
        )
        check_status(rc, f"pd_publish(slot={slot_id}, gen={generation})")
        return (int(out_seq[0]), int(out_lamport[0]))

    def consume_next(
        self,
        actor_id: int,
        cursor_seq: int = 0,
        *,
        runtime: Runtime | int = Runtime.PYTHON,
        raise_on_empty: bool = False,
    ) -> tuple[int, Event | None]:
        """Consume the next event at or after cursor_seq. Returns (next_cursor, Event | None)."""
        ptr = self._ensure_open()
        c_cursor = ffi.new("uint64_t*", int(cursor_seq))
        c_event = ffi.new("pd_event_t*")
        rc = get_lib().pd_consume_next(
            ptr,
            int(actor_id),
            int(runtime),
            c_cursor,
            c_event,
        )
        if rc == Status.ERR_EMPTY:
            if raise_on_empty:
                check_status(rc, "pd_consume_next")
            return (int(c_cursor[0]), None)
        check_status(rc, "pd_consume_next")
        return (int(c_cursor[0]), Event.from_cdata(c_event[0]))

    def verify_crc(self, slot_id: int, generation: int, expected_crc: int) -> bool:
        """Verify buffer CRC32C against expected_crc, raising CorruptDataError on mismatch."""
        ptr = self._ensure_open()
        rc = get_lib().pd_verify_buf_crc(
            ptr,
            int(slot_id),
            int(generation),
            int(expected_crc),
        )
        check_status(rc, f"pd_verify_buf_crc(slot={slot_id}, gen={generation})")
        return True

    def release(
        self,
        buf: BufferHandle | tuple[int, int],
        actor_id: int,
        prev_causal_seq: int = 0,
        *,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> int:
        """Decrement buffer refcount and free when 0. Returns release event sequence."""
        ptr = self._ensure_open()
        slot_id, generation = _unpack_buf(buf)
        out_seq = ffi.new("uint64_t*")
        rc = get_lib().pd_buf_release(
            ptr,
            int(actor_id),
            int(runtime),
            slot_id,
            generation,
            int(prev_causal_seq),
            out_seq,
        )
        check_status(rc, f"pd_buf_release(slot={slot_id}, gen={generation})")
        return int(out_seq[0])

    def log_event(
        self,
        actor_id: int,
        op: Op | int,
        slot_id: int | None = None,
        generation: int = 0,
        prev_causal_seq: int = 0,
        tag: str = "",
        meta: tuple[int, int] = (0, 0),
        *,
        runtime: Runtime | int = Runtime.PYTHON,
    ) -> tuple[int, int]:
        """Append a custom or checkpoint event to the deterministic log."""
        ptr = self._ensure_open()
        gen_int = int(generation)
        if slot_id is None:
            if gen_int != 0:
                raise InvalidArgumentError(
                    Status.ERR_INVALID,
                    "slot_id must be specified when generation is non-zero",
                )
            slot_val = 0xFFFFFFFF
        else:
            slot_val = int(slot_id)
        c_tag = _encode_cstr(tag) if tag else b""
        c_meta = _encode_meta(meta)
        out_seq = ffi.new("uint64_t*")
        out_lamport = ffi.new("uint64_t*")
        rc = get_lib().pd_log_event(
            ptr,
            int(actor_id),
            int(runtime),
            int(op),
            slot_val,
            gen_int,
            int(prev_causal_seq),
            c_tag,
            c_meta,
            out_seq,
            out_lamport,
        )
        check_status(rc, f"pd_log_event(op={op})")
        return (int(out_seq[0]), int(out_lamport[0]))

    def event_count(self) -> int:
        """Return total number of events recorded in the arena."""
        ptr = self._ensure_open()
        return int(get_lib().pd_event_count(ptr))

    def read_event(self, seq: int) -> Event:
        """Read a specific event by sequence number."""
        ptr = self._ensure_open()
        c_event = ffi.new("pd_event_t*")
        rc = get_lib().pd_read_event(ptr, int(seq), c_event)
        check_status(rc, f"pd_read_event(seq={seq})")
        return Event.from_cdata(c_event[0])

    def stats(self) -> ArenaStats:
        """Return current arena statistics snapshot."""
        ptr = self._ensure_open()
        c_stats = ffi.new("pd_arena_stats_t*")
        rc = get_lib().pd_arena_stats(ptr, c_stats)
        check_status(rc, "pd_arena_stats")
        return ArenaStats.from_cdata(c_stats[0])

    def verify_heap(self) -> bool:
        """Verify internal heap allocator invariants."""
        ptr = self._ensure_open()
        rc = get_lib().pd_arena_verify_heap(ptr)
        check_status(rc, "pd_arena_verify_heap")
        return True

    def export_trace(self, path: str | os.PathLike[str]) -> None:
        """Export deterministic causal event log to a .pdtr file."""
        ptr = self._ensure_open()
        rc = get_lib().pd_trace_export(ptr, _encode_cstr(path))
        check_status(rc, f"pd_trace_export({path!r})")

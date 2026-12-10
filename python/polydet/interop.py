"""Zero-copy DLPack and Apache Arrow C Data Interface exporters for PolyDet buffers."""

from __future__ import annotations

import ctypes
import threading
from enum import IntEnum
from typing import Any

from ._ffi import PD_MAX_DIMS, InvalidArgumentError, Status, ffi
from .arena import BufferHandle, DType, _ArenaLease

# ---------------------------------------------------------------------------
# DLPack C ABI definitions (dlpack.h)
# ---------------------------------------------------------------------------


class DLDeviceType(IntEnum):
    """DLPack device type codes matching DLDeviceType in dlpack.h."""

    kDLCPU = 1


class DLDataTypeCode(IntEnum):
    """DLPack scalar type codes matching DLDataTypeCode in dlpack.h."""

    kDLInt = 0
    kDLUInt = 1
    kDLFloat = 2


class DLDevice(ctypes.Structure):
    """DLPack device descriptor (DLDevice)."""

    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DLDataType(ctypes.Structure):
    """DLPack element data type descriptor (DLDataType)."""

    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class DLTensor(ctypes.Structure):
    """DLPack unowned tensor view descriptor (DLTensor)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    """DLPack managed tensor with C deleter callback (DLManagedTensor)."""


DL_DELETER_FUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(DLManagedTensor))

DLManagedTensor._fields_ = [
    ("dl_tensor", DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", DL_DELETER_FUNC),
]

_DLPACK_DTYPES: dict[DType, tuple[int, int, int]] = {
    DType.BYTES: (int(DLDataTypeCode.kDLUInt), 8, 1),
    DType.UINT8: (int(DLDataTypeCode.kDLUInt), 8, 1),
    DType.INT32: (int(DLDataTypeCode.kDLInt), 32, 1),
    DType.INT64: (int(DLDataTypeCode.kDLInt), 64, 1),
    DType.FLOAT32: (int(DLDataTypeCode.kDLFloat), 32, 1),
    DType.FLOAT64: (int(DLDataTypeCode.kDLFloat), 64, 1),
}

# ---------------------------------------------------------------------------
# Apache Arrow C Data Interface ABI definitions
# ---------------------------------------------------------------------------


class ArrowSchema(ctypes.Structure):
    """Apache Arrow C Data Interface schema descriptor (ArrowSchema)."""


ARROW_SCHEMA_RELEASE_FUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))

ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ARROW_SCHEMA_RELEASE_FUNC),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    """Apache Arrow C Data Interface array descriptor (ArrowArray)."""


ARROW_ARRAY_RELEASE_FUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))

ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ARROW_ARRAY_RELEASE_FUNC),
    ("private_data", ctypes.c_void_p),
]

# Static C string buffers keep ArrowSchema.format pointers permanently valid.
_ARROW_FORMAT_BUFS: dict[DType, ctypes.Array[ctypes.c_char]] = {
    DType.BYTES: ctypes.create_string_buffer(b"C"),
    DType.UINT8: ctypes.create_string_buffer(b"C"),
    DType.INT32: ctypes.create_string_buffer(b"i"),
    DType.INT64: ctypes.create_string_buffer(b"l"),
    DType.FLOAT32: ctypes.create_string_buffer(b"f"),
    DType.FLOAT64: ctypes.create_string_buffer(b"g"),
}

_NULL_ARROW_SCHEMA_RELEASE = ARROW_SCHEMA_RELEASE_FUNC()
_NULL_ARROW_ARRAY_RELEASE = ARROW_ARRAY_RELEASE_FUNC()

# ---------------------------------------------------------------------------
# Isolated CPython PyCapsule bindings & pin registries
# ---------------------------------------------------------------------------

# Use an isolated PyDLL bound to pythonapi's handle so argtypes/restype never
# mutate global ctypes.pythonapi call signatures for other callers.
_CAPSULE_DESTRUCTOR_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_PY_CAPI = ctypes.PyDLL("", handle=ctypes.pythonapi._handle)

_PY_CAPSULE_NEW = _PY_CAPI.PyCapsule_New
_PY_CAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _CAPSULE_DESTRUCTOR_FUNC]
_PY_CAPSULE_NEW.restype = ctypes.py_object

# PyCapsule_Destructor receives an object whose ob_refcnt is already 0, so
# capsule helpers invoked from it must take raw c_void_p rather than py_object.
_PY_CAPSULE_IS_VALID = _PY_CAPI.PyCapsule_IsValid
_PY_CAPSULE_IS_VALID.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PY_CAPSULE_IS_VALID.restype = ctypes.c_int

_PY_CAPSULE_GET_POINTER = _PY_CAPI.PyCapsule_GetPointer
_PY_CAPSULE_GET_POINTER.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PY_CAPSULE_GET_POINTER.restype = ctypes.c_void_p

# PyCapsule stores the raw const char* name without copying; keep eternal C storage.
_DLPACK_CAPSULE_NAME_BUF = ctypes.create_string_buffer(b"dltensor")

_REGISTRY_LOCK = threading.Lock()
_DLPACK_REGISTRY: dict[int, _DLPackContext] = {}
_ARROW_REGISTRY: dict[int, _ArrowContext] = {}


class _DLPackContext:
    """Pins DLManagedTensor backing arrays, callbacks, and arena view lease."""

    def __init__(
        self,
        managed: DLManagedTensor,
        shape_arr: Any,
        strides_arr: Any,
        lease: _ArenaLease,
        deleter_cb: Any,
    ) -> None:
        self.managed = managed
        self.shape_arr = shape_arr
        self.strides_arr = strides_arr
        self.lease = lease
        self.deleter_cb = deleter_cb
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.lease.release_view()


def _make_dlpack_callbacks(
    registry: dict[int, _DLPackContext],
    lock: threading.Lock,
    capsule_name_buf: ctypes.Array[ctypes.c_char],
    py_is_valid: Any,
    py_get_pointer: Any,
) -> tuple[Any, Any]:
    """Create closure-bound DLPack deleter and capsule destructor callbacks."""
    c_void_p = ctypes.c_void_p
    cast = ctypes.cast
    ptr_type = ctypes.POINTER(DLManagedTensor)

    @DL_DELETER_FUNC
    def dl_deleter(managed_ptr: Any) -> None:
        if not managed_ptr:
            return
        addr = cast(managed_ptr, c_void_p).value
        if addr is None:
            return
        with lock:
            ctx = registry.pop(addr, None)
        if ctx is not None:
            ctx.release()

    @_CAPSULE_DESTRUCTOR_FUNC
    def capsule_destructor(cap_ptr: Any) -> None:
        if not cap_ptr:
            return
        # Skip consumed capsules whose name was changed (e.g. "used_dltensor").
        if not py_is_valid(cap_ptr, capsule_name_buf):
            return
        managed_addr = py_get_pointer(cap_ptr, capsule_name_buf)
        if not managed_addr:
            return
        mt_ptr = cast(managed_addr, ptr_type)
        deleter = mt_ptr.contents.deleter
        if bool(deleter):
            deleter(mt_ptr)
        else:
            with lock:
                ctx = registry.pop(int(managed_addr), None)
            if ctx is not None:
                ctx.release()

    return dl_deleter, capsule_destructor


_DL_DELETER_CB, _DLPACK_CAPSULE_DESTRUCTOR_CB = _make_dlpack_callbacks(
    _DLPACK_REGISTRY,
    _REGISTRY_LOCK,
    _DLPACK_CAPSULE_NAME_BUF,
    _PY_CAPSULE_IS_VALID,
    _PY_CAPSULE_GET_POINTER,
)


class _ArrowContext:
    """Tracks ArrowArray/ArrowSchema release state and pins the arena lease."""

    def __init__(
        self,
        key: int,
        token: ctypes.c_uint8,
        buffers_arr: Any,
        lease: _ArenaLease,
        schema_release_cb: Any,
        array_release_cb: Any,
    ) -> None:
        self.key = key
        self.token = token
        self.buffers_arr = buffers_arr
        self.lease = lease
        self.schema_release_cb = schema_release_cb
        self.array_release_cb = array_release_cb
        self.schema_released = False
        self.array_released = False
        self.lease_released = False

    def complete_release_locked(
        self,
        *,
        schema: bool = False,
        array: bool = False,
    ) -> _ArenaLease | None:
        if schema:
            self.schema_released = True
        if array:
            self.array_released = True
        if self.schema_released and self.array_released and not self.lease_released:
            self.lease_released = True
            return self.lease
        return None


def _make_arrow_release_callbacks(
    registry: dict[int, _ArrowContext],
    lock: threading.Lock,
    null_schema_release: Any,
    null_array_release: Any,
) -> tuple[Any, Any]:
    """Create closure-bound ArrowSchema and ArrowArray release callbacks."""

    @ARROW_SCHEMA_RELEASE_FUNC
    def release_schema(schema_ptr: Any) -> None:
        if not schema_ptr:
            return
        lease_to_release: _ArenaLease | None = None
        with lock:
            schema = schema_ptr.contents
            if not bool(schema.release):
                return
            key = schema.private_data
            schema.release = null_schema_release
            ctx = registry.get(int(key)) if key is not None else None
            if ctx is not None:
                lease_to_release = ctx.complete_release_locked(schema=True)
                if lease_to_release is not None:
                    registry.pop(ctx.key, None)
        if lease_to_release is not None:
            lease_to_release.release_view()

    @ARROW_ARRAY_RELEASE_FUNC
    def release_array(array_ptr: Any) -> None:
        if not array_ptr:
            return
        lease_to_release: _ArenaLease | None = None
        with lock:
            array = array_ptr.contents
            if not bool(array.release):
                return
            key = array.private_data
            array.release = null_array_release
            ctx = registry.get(int(key)) if key is not None else None
            if ctx is not None:
                lease_to_release = ctx.complete_release_locked(array=True)
                if lease_to_release is not None:
                    registry.pop(ctx.key, None)
        if lease_to_release is not None:
            lease_to_release.release_view()

    return release_schema, release_array


_ARROW_SCHEMA_RELEASE_CB, _ARROW_ARRAY_RELEASE_CB = _make_arrow_release_callbacks(
    _ARROW_REGISTRY,
    _REGISTRY_LOCK,
    _NULL_ARROW_SCHEMA_RELEASE,
    _NULL_ARROW_ARRAY_RELEASE,
)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_buffer_dtype(buf: BufferHandle) -> DType:
    if not isinstance(buf, BufferHandle):
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Expected a BufferHandle, got {type(buf).__name__}",
        )
    try:
        dtype_enum = buf.dtype if isinstance(buf.dtype, DType) else DType(int(buf.dtype))
    except (ValueError, TypeError) as exc:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Unsupported PolyDet dtype: {buf.dtype!r}",
        ) from exc
    if dtype_enum not in _DLPACK_DTYPES:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Unsupported PolyDet dtype: {dtype_enum!r}",
        )
    return dtype_enum


def _resolve_dlpack_layout(
    buf: BufferHandle,
    dtype_enum: DType,
    actual_size: int,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    itemsize = dtype_enum.itemsize
    raw_ndim = int(buf.ndim)
    if raw_ndim < 0 or raw_ndim > PD_MAX_DIMS:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Unsupported buffer ndim={raw_ndim} (expected 0..{PD_MAX_DIMS})",
        )

    if raw_ndim == 0:
        if dtype_enum in (DType.BYTES, DType.UINT8):
            return (1, (actual_size,), (1,))
        if actual_size % itemsize != 0:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Buffer byte size {actual_size} is not a multiple of dtype "
                f"{dtype_enum.name} itemsize ({itemsize})",
            )
        if actual_size == itemsize:
            return (0, (), ())
        return (1, (actual_size // itemsize,), (1,))

    if len(buf.shape) < raw_ndim or len(buf.strides) < raw_ndim:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Buffer metadata incomplete for ndim={raw_ndim}: "
            f"shape={buf.shape}, strides={buf.strides}",
        )

    shape = tuple(int(d) for d in buf.shape[:raw_ndim])
    byte_strides = tuple(int(s) for s in buf.strides[:raw_ndim])
    if any(d < 0 for d in shape):
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Negative dimension in buffer shape: {shape}",
        )

    elem_strides: list[int] = []
    for axis, byte_stride in enumerate(byte_strides):
        if byte_stride % itemsize != 0:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Stride at axis {axis} ({byte_stride} bytes) is not aligned to "
                f"{dtype_enum.name} itemsize ({itemsize} bytes)",
            )
        elem_strides.append(byte_stride // itemsize)

    if all(d > 0 for d in shape) and all(s >= 0 for s in byte_strides):
        required_bytes = itemsize + sum((d - 1) * s for d, s in zip(shape, byte_strides))
        if required_bytes > actual_size:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Strided tensor span ({required_bytes} bytes) exceeds buffer size ({actual_size} bytes)",
            )

    return (raw_ndim, shape, tuple(elem_strides))


def _resolve_arrow_length(
    buf: BufferHandle,
    dtype_enum: DType,
    actual_size: int,
) -> int:
    itemsize = dtype_enum.itemsize
    raw_ndim = int(buf.ndim)

    if raw_ndim == 0:
        if dtype_enum in (DType.BYTES, DType.UINT8):
            return actual_size
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Arrow C Data Interface requires contiguous 1-D or flat BYTES/UINT8 layout; "
            f"got ndim=0 with dtype={dtype_enum.name}",
        )

    if raw_ndim != 1:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Arrow C Data Interface only supports 1-D contiguous buffers, got ndim={raw_ndim}",
        )

    if len(buf.shape) < 1 or len(buf.strides) < 1:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Incomplete 1-D metadata: shape={buf.shape}, strides={buf.strides}",
        )

    length = int(buf.shape[0])
    byte_stride = int(buf.strides[0])
    if length < 0:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Negative 1-D length {length}",
        )
    if byte_stride != itemsize:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"Arrow C Data Interface requires contiguous stride {itemsize} bytes "
            f"for {dtype_enum.name}, got stride={byte_stride}",
        )
    if length * itemsize > actual_size:
        raise InvalidArgumentError(
            Status.ERR_INVALID,
            f"1-D buffer payload ({length * itemsize} bytes) exceeds buffer size ({actual_size} bytes)",
        )
    return length


# ---------------------------------------------------------------------------
# Public DLPack exporter & wrapper
# ---------------------------------------------------------------------------


def export_dlpack(buf: BufferHandle) -> Any:
    """Export a PolyDet BufferHandle as a zero-copy DLPack 'dltensor' PyCapsule."""
    dtype_enum = _validate_buffer_dtype(buf)
    dl_code, dl_bits, dl_lanes = _DLPACK_DTYPES[dtype_enum]

    lease = buf._arena._lease
    arena_ptr = lease.acquire_view()
    adopted = False
    try:
        data_ptr, actual_size = buf._resolve_ptr(arena_ptr)
        data_addr = 0 if data_ptr == ffi.NULL else int(ffi.cast("uintptr_t", data_ptr))
        ndim, shape, elem_strides = _resolve_dlpack_layout(buf, dtype_enum, actual_size)

        if ndim > 0:
            shape_arr: Any = (ctypes.c_int64 * ndim)(*shape)
            strides_arr: Any = (ctypes.c_int64 * ndim)(*elem_strides)
            shape_ptr = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
            strides_ptr = ctypes.cast(strides_arr, ctypes.POINTER(ctypes.c_int64))
        else:
            shape_arr = None
            strides_arr = None
            shape_ptr = None
            strides_ptr = None

        managed = DLManagedTensor()
        managed.dl_tensor.data = data_addr
        managed.dl_tensor.device = DLDevice(int(DLDeviceType.kDLCPU), 0)
        managed.dl_tensor.ndim = ndim
        managed.dl_tensor.dtype = DLDataType(dl_code, dl_bits, dl_lanes)
        managed.dl_tensor.shape = shape_ptr
        managed.dl_tensor.strides = strides_ptr
        managed.dl_tensor.byte_offset = 0
        managed.deleter = _DL_DELETER_CB

        managed_addr = ctypes.addressof(managed)
        managed.manager_ctx = managed_addr

        ctx = _DLPackContext(
            managed=managed,
            shape_arr=shape_arr,
            strides_arr=strides_arr,
            lease=lease,
            deleter_cb=_DL_DELETER_CB,
        )
        with _REGISTRY_LOCK:
            _DLPACK_REGISTRY[managed_addr] = ctx
        try:
            capsule = _PY_CAPSULE_NEW(
                managed_addr,
                _DLPACK_CAPSULE_NAME_BUF,
                _DLPACK_CAPSULE_DESTRUCTOR_CB,
            )
        except BaseException:
            with _REGISTRY_LOCK:
                _DLPACK_REGISTRY.pop(managed_addr, None)
            raise

        adopted = True
        return capsule
    finally:
        if not adopted:
            lease.release_view()


class DLPackBuffer:
    """Lightweight DLPack protocol wrapper implementing __dlpack__ and __dlpack_device__."""

    def __init__(self, buf: BufferHandle) -> None:
        if not isinstance(buf, BufferHandle):
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Expected a BufferHandle, got {type(buf).__name__}",
            )
        self._buf = buf

    @property
    def buffer(self) -> BufferHandle:
        return self._buf

    def __dlpack_device__(self) -> tuple[int, int]:
        return (int(DLDeviceType.kDLCPU), 0)

    def __dlpack__(
        self,
        stream: int | None = None,
        *,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        if stream is not None:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"CPU DLPack export only supports stream=None, got {stream!r}",
            )
        if dl_device is not None and tuple(dl_device) != (int(DLDeviceType.kDLCPU), 0):
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                f"Unsupported dl_device={dl_device!r}; only CPU (1, 0) is supported",
            )
        if copy is True:
            raise InvalidArgumentError(
                Status.ERR_INVALID,
                "DLPackBuffer only supports zero-copy export (copy=True is not supported)",
            )
        _ = max_version
        return export_dlpack(self._buf)

    def __repr__(self) -> str:
        return f"DLPackBuffer({self._buf!r})"


# ---------------------------------------------------------------------------
# Public Apache Arrow C Data Interface exporter & handle
# ---------------------------------------------------------------------------


class ArrowExport:
    """Zero-copy Arrow C Data Interface export holding ArrowSchema and ArrowArray."""

    def __init__(
        self,
        schema: ArrowSchema,
        array: ArrowArray,
        ctx: _ArrowContext,
    ) -> None:
        self._schema = schema
        self._array = array
        self._ctx = ctx
        self._schema_cptr = ctypes.pointer(self._schema)
        self._array_cptr = ctypes.pointer(self._array)
        self._schema_addr = ctypes.addressof(self._schema)
        self._array_addr = ctypes.addressof(self._array)

    @property
    def schema(self) -> ArrowSchema:
        return self._schema

    @property
    def array(self) -> ArrowArray:
        return self._array

    @property
    def schema_ptr(self) -> int:
        return self._schema_addr

    @property
    def array_ptr(self) -> int:
        return self._array_addr

    @property
    def released(self) -> bool:
        return self._ctx.lease_released

    def release(self) -> None:
        """Idempotently invoke any unreleased ArrowArray and ArrowSchema callbacks."""
        # Skip structs whose release callback was already called or cleared by C move.
        arr_rel = self._array.release
        if bool(arr_rel):
            arr_rel(self._array_cptr)
        sch_rel = self._schema.release
        if bool(sch_rel):
            sch_rel(self._schema_cptr)

    def close(self) -> None:
        """Alias for release()."""
        self.release()

    def __enter__(self) -> ArrowExport:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"ArrowExport(format={self._schema.format!r}, length={self._array.length}, "
            f"released={self.released})"
        )


def export_arrow_c_data(buf: BufferHandle) -> ArrowExport:
    """Export a 1-D contiguous PolyDet BufferHandle via the Arrow C Data Interface."""
    dtype_enum = _validate_buffer_dtype(buf)
    fmt_buf = _ARROW_FORMAT_BUFS[dtype_enum]

    lease = buf._arena._lease
    arena_ptr = lease.acquire_view()
    adopted = False
    try:
        data_ptr, actual_size = buf._resolve_ptr(arena_ptr)
        data_addr = 0 if data_ptr == ffi.NULL else int(ffi.cast("uintptr_t", data_ptr))
        length = _resolve_arrow_length(buf, dtype_enum, actual_size)

        token = ctypes.c_uint8(1)
        ctx_key = ctypes.addressof(token)
        buffers_arr = (ctypes.c_void_p * 2)(0, data_addr)

        schema = ArrowSchema()
        schema.format = ctypes.cast(fmt_buf, ctypes.c_char_p)
        schema.name = None
        schema.metadata = None
        schema.flags = 0
        schema.n_children = 0
        schema.children = None
        schema.dictionary = None
        schema.release = _ARROW_SCHEMA_RELEASE_CB
        schema.private_data = ctx_key

        array = ArrowArray()
        array.length = length
        array.null_count = 0
        array.offset = 0
        array.n_buffers = 2
        array.n_children = 0
        array.buffers = ctypes.cast(buffers_arr, ctypes.POINTER(ctypes.c_void_p))
        array.children = None
        array.dictionary = None
        array.release = _ARROW_ARRAY_RELEASE_CB
        array.private_data = ctx_key

        ctx = _ArrowContext(
            key=ctx_key,
            token=token,
            buffers_arr=buffers_arr,
            lease=lease,
            schema_release_cb=_ARROW_SCHEMA_RELEASE_CB,
            array_release_cb=_ARROW_ARRAY_RELEASE_CB,
        )
        with _REGISTRY_LOCK:
            _ARROW_REGISTRY[ctx_key] = ctx

        adopted = True
        return ArrowExport(schema=schema, array=array, ctx=ctx)
    finally:
        if not adopted:
            lease.release_view()


__all__ = [
    "ARROW_ARRAY_RELEASE_FUNC",
    "ARROW_SCHEMA_RELEASE_FUNC",
    "ArrowArray",
    "ArrowExport",
    "ArrowSchema",
    "DL_DELETER_FUNC",
    "DLDataType",
    "DLDataTypeCode",
    "DLDevice",
    "DLDeviceType",
    "DLManagedTensor",
    "DLPackBuffer",
    "DLTensor",
    "export_arrow_c_data",
    "export_dlpack",
]

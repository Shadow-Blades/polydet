"""Unit tests for PolyDet DLPack and Apache Arrow C Data Interface interop."""

from __future__ import annotations

import ctypes
import gc
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from polydet import (
    Arena,
    DType,
    InvalidArgumentError,
    PolyDetError,
    Runtime,
    StaleGenerationError,
    Status,
)
from polydet._ffi import ffi, get_lib
from polydet.interop import (
    _ARROW_REGISTRY,
    _DLPACK_REGISTRY,
    _NULL_ARROW_ARRAY_RELEASE,
    _NULL_ARROW_SCHEMA_RELEASE,
    ArrowArray,
    ArrowSchema,
    DLDataType,
    DLDevice,
    DLManagedTensor,
    DLPackBuffer,
    DLTensor,
    export_arrow_c_data,
    export_dlpack,
)

MAX_TEST_ARENA_BYTES = 8 * 1024 * 1024


def _create_test_sandbox() -> tempfile.TemporaryDirectory[str]:
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir() and os.access(shm_dir, os.W_OK | os.X_OK):
        try:
            return tempfile.TemporaryDirectory(prefix="polydet_interop_test_", dir=str(shm_dir))
        except OSError:
            pass
    return tempfile.TemporaryDirectory(prefix="polydet_interop_test_")


class _InteropTestBase(unittest.TestCase):
    _counter = 0

    def setUp(self) -> None:
        self._sandbox_tmp = _create_test_sandbox()
        self._sandbox_dir = Path(self._sandbox_tmp.name)
        self._arenas: list[Arena] = []
        self._arena_paths: list[Path] = []

    def tearDown(self) -> None:
        for arena in reversed(self._arenas):
            try:
                arena.close()
            except Exception:
                pass
        for apath in reversed(self._arena_paths):
            try:
                Arena.unlink(apath)
            except Exception:
                pass
            try:
                apath.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            self._sandbox_tmp.cleanup()
        except Exception:
            pass
        gc.collect()
        self.assertEqual(len(_DLPACK_REGISTRY), 0)
        self.assertEqual(len(_ARROW_REGISTRY), 0)

    def _new_arena_path(self, label: str) -> Path:
        _InteropTestBase._counter += 1
        path = self._sandbox_dir / f"interop_{os.getpid()}_{_InteropTestBase._counter}_{label}.pd"
        path.unlink(missing_ok=True)
        self._arena_paths.append(path)
        return path

    def _create_arena(self, label: str, arena_bytes: int = 2 * 1024 * 1024) -> tuple[Arena, Path]:
        self.assertLessEqual(arena_bytes, MAX_TEST_ARENA_BYTES)
        path = self._new_arena_path(label)
        arena = Arena.create(path, arena_bytes=arena_bytes, ring_capacity=64, seed=0x4242)
        arena.register_actor(1, Runtime.PYTHON)
        self._arenas.append(arena)
        return arena, path


class TestABIStructLayouts(unittest.TestCase):
    """Verify DLPack and Arrow C Data Interface ctypes struct sizes."""

    def test_ctypes_struct_sizes(self) -> None:
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        if ptr_size == 8:
            self.assertEqual(ctypes.sizeof(DLDevice), 8)
            self.assertEqual(ctypes.sizeof(DLDataType), 4)
            self.assertEqual(ctypes.sizeof(DLTensor), 48)
            self.assertEqual(ctypes.sizeof(DLManagedTensor), 64)
            self.assertEqual(ctypes.sizeof(ArrowSchema), 72)
            self.assertEqual(ctypes.sizeof(ArrowArray), 80)
        else:
            self.assertEqual(ctypes.sizeof(DLDevice), 8)
            self.assertEqual(ctypes.sizeof(DLDataType), 4)


class TestDLPackInterop(_InteropTestBase):
    """Zero-copy DLPack export and lease lifetime tests."""

    def test_dlpack_nd_all_dtypes_zero_copy_mutation_and_lease_lifetime(self) -> None:
        shapes = [(6,), (2, 3), (2, 2, 3)]
        dtypes = [
            (np.uint8, ctypes.c_uint8, 7),
            (np.int32, ctypes.c_int32, -123456),
            (np.int64, ctypes.c_int64, -9876543210123),
            (np.float32, ctypes.c_float, 3.25),
            (np.float64, ctypes.c_double, -42.625),
        ]

        for np_dtype, c_type, sentinel in dtypes:
            for shape in shapes:
                with self.subTest(dtype=np_dtype.__name__, shape=shape):
                    arena, path = self._create_arena(f"dl_{np_dtype.__name__}_{len(shape)}d")
                    buf = arena.alloc_array(1, shape, dtype=np_dtype)
                    arr = buf.as_numpy()
                    expected = np.arange(arr.size, dtype=np_dtype).reshape(shape)
                    arr[:] = expected

                    dl_buf = DLPackBuffer(buf)
                    self.assertEqual(dl_buf.__dlpack_device__(), (1, 0))
                    np_dl = np.from_dlpack(dl_buf)

                    self.assertEqual(np_dl.shape, shape)
                    self.assertEqual(np_dl.dtype, np.dtype(np_dtype))
                    self.assertEqual(np_dl.strides, arr.strides)
                    self.assertEqual(np_dl.__array_interface__["data"][0], buf.data_address)
                    np.testing.assert_array_equal(np_dl, expected)

                    # Direction 1: mutating PolyDet NumPy view is immediately visible in np_dl.
                    flat_idx = (0,) * len(shape)
                    arr[flat_idx] = sentinel
                    self.assertEqual(np_dl[flat_idx], np_dtype(sentinel))

                    # Direction 2: mutating at np_dl's backing pointer is immediately visible in arr.
                    new_val = np_dtype(42)
                    if np_dl.flags.writeable:
                        np_dl[flat_idx] = new_val
                    else:
                        c_ptr = ctypes.cast(
                            np_dl.__array_interface__["data"][0],
                            ctypes.POINTER(c_type),
                        )
                        c_ptr[0] = new_val
                    self.assertEqual(arr[flat_idx], new_val)
                    self.assertEqual(np_dl[flat_idx], new_val)

                    snapshot = np_dl.copy()
                    # Drop PolyDet handles and close arena while np_dl remains live.
                    del arr, buf, dl_buf
                    gc.collect()
                    arena.close()
                    gc.collect()

                    self.assertTrue(arena.is_closed)
                    self.assertEqual(arena._lease._live_views, 1)
                    self.assertIsNotNone(arena._lease._ptr)
                    self.assertEqual(len(_DLPACK_REGISTRY), 1)
                    np.testing.assert_array_equal(np_dl, snapshot)

                    # Deleting np_dl triggers DLManagedTensor.deleter and closes the arena.
                    del np_dl
                    gc.collect()
                    self.assertEqual(arena._lease._live_views, 0)
                    self.assertIsNone(arena._lease._ptr)
                    self.assertEqual(len(_DLPACK_REGISTRY), 0)

                    # Verify persisted data in a fresh mapping before cleanup.
                    with Arena.open(path) as reopened:
                        self.assertEqual(reopened.stats().active_slots, 1)

    def test_dlpack_bytes_scalar_and_strided_layouts(self) -> None:
        arena, _ = self._create_arena("dl_extra")

        raw = arena.alloc_bytes(1, 16)
        raw.as_memoryview()[:] = bytes(range(16))
        np_raw = np.from_dlpack(DLPackBuffer(raw))
        self.assertEqual(np_raw.dtype, np.dtype(np.uint8))
        self.assertEqual(np_raw.shape, (16,))
        self.assertEqual(np_raw.__array_interface__["data"][0], raw.data_address)
        np.testing.assert_array_equal(np_raw, np.arange(16, dtype=np.uint8))
        del np_raw
        gc.collect()
        arena.release(raw, 1)

        # 0-D scalar
        scalar = arena.alloc_array(1, (), dtype=np.float64)
        scalar.as_numpy()[()] = 19.75
        np_scalar = np.from_dlpack(DLPackBuffer(scalar))
        self.assertEqual(np_scalar.shape, ())
        self.assertEqual(float(np_scalar), 19.75)
        self.assertEqual(np_scalar.__array_interface__["data"][0], scalar.data_address)
        del np_scalar
        gc.collect()
        arena.release(scalar, 1)

        # Zero-stride broadcast tensor allocated directly via C API
        lib = get_lib()
        c_shape = ffi.new("int64_t[4]", [3, 4, 0, 0])
        c_strides = ffi.new("int64_t[4]", [0, 0, 0, 0])
        out_slot = ffi.new("uint32_t*")
        out_gen = ffi.new("uint32_t*")
        rc = lib.pd_buf_alloc(
            arena._ensure_open(),
            1,
            int(Runtime.PYTHON),
            4,
            int(DType.INT32),
            2,
            c_shape,
            c_strides,
            out_slot,
            out_gen,
        )
        self.assertEqual(rc, Status.OK)
        bcast = arena.open_buffer(int(out_slot[0]), int(out_gen[0]), acquire=False)
        bcast.as_memoryview()[:] = np.int32(77).tobytes()
        np_bcast = np.from_dlpack(DLPackBuffer(bcast))
        self.assertEqual(np_bcast.shape, (3, 4))
        self.assertEqual(np_bcast.strides, (0, 0))
        np.testing.assert_array_equal(np_bcast, np.full((3, 4), 77, dtype=np.int32))
        del np_bcast
        gc.collect()
        arena.release(bcast, 1)

    def test_dlpack_unconsumed_and_consumed_capsule_cleanup(self) -> None:
        arena, _ = self._create_arena("dl_capsule")
        buf = arena.alloc_array(1, (4,), dtype=np.int32)
        buf.as_numpy()[:] = [10, 20, 30, 40]

        # Unconsumed "dltensor" capsule must release lease on GC.
        cap = export_dlpack(buf)
        self.assertEqual(arena._lease._live_views, 1)
        self.assertEqual(len(_DLPACK_REGISTRY), 1)

        py = ctypes.PyDLL("", handle=ctypes.pythonapi._handle)
        py.PyCapsule_GetName.argtypes = [ctypes.py_object]
        py.PyCapsule_GetName.restype = ctypes.c_char_p
        py.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
        py.PyCapsule_SetName.restype = ctypes.c_int
        py.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        py.PyCapsule_GetPointer.restype = ctypes.c_void_p

        self.assertEqual(py.PyCapsule_GetName(cap), b"dltensor")
        del buf
        arena.close()
        gc.collect()
        self.assertEqual(arena._lease._live_views, 1)
        self.assertIsNotNone(arena._lease._ptr)

        del cap
        gc.collect()
        self.assertEqual(arena._lease._live_views, 0)
        self.assertIsNone(arena._lease._ptr)
        self.assertEqual(len(_DLPACK_REGISTRY), 0)

        # Consumed "used_dltensor" capsule must NOT free DLManagedTensor on capsule GC.
        arena2, _ = self._create_arena("dl_used_capsule")
        buf2 = arena2.alloc_array(1, (4,), dtype=np.int32)
        cap2 = export_dlpack(buf2)
        mt_addr = py.PyCapsule_GetPointer(cap2, b"dltensor")
        used_name = ctypes.create_string_buffer(b"used_dltensor")
        self.assertEqual(py.PyCapsule_SetName(cap2, used_name), 0)

        del cap2
        gc.collect()
        self.assertEqual(arena2._lease._live_views, 1)
        self.assertEqual(len(_DLPACK_REGISTRY), 1)

        mt_ptr = ctypes.cast(mt_addr, ctypes.POINTER(DLManagedTensor))
        mt_ptr.contents.deleter(mt_ptr)
        self.assertEqual(arena2._lease._live_views, 0)
        self.assertEqual(len(_DLPACK_REGISTRY), 0)
        arena2.release(buf2, 1)

    def test_dlpack_unaligned_stride_and_error_handling(self) -> None:
        arena, _ = self._create_arena("dl_errors")
        lib = get_lib()

        # Allocate INT32 buffer with byte stride 6 (not divisible by 4).
        c_shape = ffi.new("int64_t[4]", [2, 0, 0, 0])
        c_strides = ffi.new("int64_t[4]", [6, 0, 0, 0])
        out_slot = ffi.new("uint32_t*")
        out_gen = ffi.new("uint32_t*")
        rc = lib.pd_buf_alloc(
            arena._ensure_open(),
            1,
            int(Runtime.PYTHON),
            12,
            int(DType.INT32),
            1,
            c_shape,
            c_strides,
            out_slot,
            out_gen,
        )
        self.assertEqual(rc, Status.OK)
        unaligned = arena.open_buffer(int(out_slot[0]), int(out_gen[0]), acquire=False)
        with self.assertRaises(InvalidArgumentError):
            export_dlpack(unaligned)
        with self.assertRaises(InvalidArgumentError):
            np.from_dlpack(DLPackBuffer(unaligned))
        self.assertEqual(arena._lease._live_views, 0)
        arena.release(unaligned, 1)

        # Misaligned 0-D raw byte buffer typed as INT32.
        misaligned_bytes = arena.alloc_bytes(1, 10, dtype=DType.INT32)
        with self.assertRaises(InvalidArgumentError):
            export_dlpack(misaligned_bytes)
        self.assertEqual(arena._lease._live_views, 0)
        arena.release(misaligned_bytes, 1)

        # Invalid DLPackBuffer arguments and __dlpack__ options.
        with self.assertRaises(InvalidArgumentError):
            export_dlpack("not-a-buffer")  # type: ignore[arg-type]
        with self.assertRaises(InvalidArgumentError):
            DLPackBuffer("not-a-buffer")  # type: ignore[arg-type]

        valid = arena.alloc_array(1, (4,), dtype=np.float32)
        dl_buf = DLPackBuffer(valid)
        with self.assertRaises(InvalidArgumentError):
            dl_buf.__dlpack__(stream=1)
        with self.assertRaises(InvalidArgumentError):
            dl_buf.__dlpack__(dl_device=(2, 0))
        with self.assertRaises(InvalidArgumentError):
            dl_buf.__dlpack__(copy=True)
        self.assertEqual(arena._lease._live_views, 0)

        # Stale generation after release and closed arena must reject exports cleanly.
        arena.release(valid, 1)
        with self.assertRaises(StaleGenerationError):
            export_dlpack(valid)
        self.assertEqual(arena._lease._live_views, 0)

        valid2 = arena.alloc_array(1, (4,), dtype=np.float32)
        arena.close()
        with self.assertRaises(PolyDetError):
            export_dlpack(valid2)
        self.assertEqual(arena._lease._live_views, 0)


class TestArrowCDataInterop(_InteropTestBase):
    """Zero-copy Apache Arrow C Data Interface export and lease lifetime tests."""

    def test_arrow_formats_buffers_and_direct_ctypes_read(self) -> None:
        arena, _ = self._create_arena("arrow_formats")

        # DType.BYTES 1-D raw byte buffer -> format "C"
        raw = arena.alloc_bytes(1, 8, dtype=DType.BYTES)
        raw_payload = b"POLYDET!"
        raw.as_memoryview()[:] = raw_payload
        with export_arrow_c_data(raw) as exp:
            self.assertEqual(exp.schema.format, b"C")
            self.assertEqual(exp.array.length, 8)
            self.assertEqual(exp.array.null_count, 0)
            self.assertEqual(exp.array.offset, 0)
            self.assertEqual(exp.array.n_buffers, 2)
            self.assertIsNone(exp.array.buffers[0])
            self.assertEqual(exp.array.buffers[1], raw.data_address)
            read_bytes = bytes((ctypes.c_uint8 * 8).from_address(exp.array.buffers[1]))
            self.assertEqual(read_bytes, raw_payload)
        self.assertTrue(exp.released)
        arena.release(raw, 1)

        # Flat ndim=0 BYTES buffer allocated via C API -> format "C", length=actual_size
        lib = get_lib()
        out_slot = ffi.new("uint32_t*")
        out_gen = ffi.new("uint32_t*")
        rc = lib.pd_buf_alloc(
            arena._ensure_open(),
            1,
            int(Runtime.PYTHON),
            5,
            int(DType.BYTES),
            0,
            ffi.NULL,
            ffi.NULL,
            out_slot,
            out_gen,
        )
        self.assertEqual(rc, Status.OK)
        flat_bytes = arena.open_buffer(int(out_slot[0]), int(out_gen[0]), acquire=False)
        flat_bytes.as_memoryview()[:] = b"ABCDE"
        with export_arrow_c_data(flat_bytes) as exp_flat:
            self.assertEqual(exp_flat.schema.format, b"C")
            self.assertEqual(exp_flat.array.length, 5)
            self.assertEqual(exp_flat.array.n_buffers, 2)
            self.assertIsNone(exp_flat.array.buffers[0])
            self.assertEqual(exp_flat.array.buffers[1], flat_bytes.data_address)
            self.assertEqual(ctypes.string_at(exp_flat.array.buffers[1], 5), b"ABCDE")
        arena.release(flat_bytes, 1)

        # Typed 1-D contiguous buffers across UINT8, INT32, INT64, FLOAT32, FLOAT64
        cases = [
            (np.uint8, b"C", ctypes.c_uint8, [1, 2, 250, 255]),
            (np.int32, b"i", ctypes.c_int32, [-10, 0, 42, 1024]),
            (np.int64, b"l", ctypes.c_int64, [-10**12, 7, 99, 10**12]),
            (np.float32, b"f", ctypes.c_float, [1.5, -2.25, 0.0, 8.75]),
            (np.float64, b"g", ctypes.c_double, [3.14159, -0.5, 100.25, 0.0]),
        ]
        for np_dt, expected_fmt, c_type, values in cases:
            with self.subTest(dtype=np_dt.__name__):
                buf = arena.alloc_array(1, (len(values),), dtype=np_dt)
                arr = buf.as_numpy()
                arr[:] = values

                exp = export_arrow_c_data(buf)
                schema_view = ArrowSchema.from_address(exp.schema_ptr)
                array_view = ArrowArray.from_address(exp.array_ptr)

                self.assertEqual(schema_view.format, expected_fmt)
                self.assertEqual(schema_view.flags, 0)
                self.assertEqual(schema_view.n_children, 0)
                self.assertEqual(array_view.length, len(values))
                self.assertEqual(array_view.null_count, 0)
                self.assertEqual(array_view.offset, 0)
                self.assertEqual(array_view.n_buffers, 2)
                self.assertEqual(array_view.n_children, 0)
                self.assertIsNone(array_view.buffers[0])
                self.assertEqual(array_view.buffers[1], buf.data_address)

                # Read bytes and typed values directly from ArrowArray.buffers[1].
                raw_view = bytes((ctypes.c_uint8 * buf.size).from_address(array_view.buffers[1]))
                self.assertEqual(raw_view, arr.tobytes())
                typed_view = list((c_type * len(values)).from_address(array_view.buffers[1]))
                self.assertEqual(typed_view, values)

                # Mutating shared memory reflects immediately through ArrowArray.buffers[1].
                arr[1] = 17
                updated = (c_type * len(values)).from_address(array_view.buffers[1])
                self.assertEqual(updated[1], 17)

                exp.release()
                exp.release()  # idempotent
                exp.close()
                self.assertTrue(exp.released)
                self.assertFalse(bool(exp.array.release))
                self.assertFalse(bool(exp.schema.release))
                del arr
                arena.release(buf, 1)

    def test_arrow_survives_arena_close_and_requires_both_releases(self) -> None:
        # Case 1: ArrowArray.release first, then ArrowSchema.release.
        arena1, _ = self._create_arena("arrow_order1")
        buf1 = arena1.alloc_array(1, (4,), dtype=np.int32)
        buf1.as_numpy()[:] = [11, 22, 33, 44]
        exp1 = export_arrow_c_data(buf1)
        expected_bytes1 = buf1.as_numpy().tobytes()
        del buf1
        arena1.close()
        gc.collect()

        self.assertTrue(arena1.is_closed)
        self.assertEqual(arena1._lease._live_views, 1)
        self.assertIsNotNone(arena1._lease._ptr)
        self.assertEqual(ctypes.string_at(exp1.array.buffers[1], 16), expected_bytes1)

        exp1.array.release(ctypes.byref(exp1.array))
        self.assertFalse(bool(exp1.array.release))
        self.assertTrue(bool(exp1.schema.release))
        self.assertFalse(exp1.released)
        self.assertEqual(arena1._lease._live_views, 1)
        self.assertIsNotNone(arena1._lease._ptr)
        self.assertEqual(ctypes.string_at(exp1.array.buffers[1], 16), expected_bytes1)

        # Idempotent duplicate release call via exp1.release() finishes schema only.
        exp1.release()
        self.assertTrue(exp1.released)
        self.assertEqual(arena1._lease._live_views, 0)
        self.assertIsNone(arena1._lease._ptr)
        exp1.release()

        # Case 2: ArrowSchema.release first, then ArrowArray.release.
        arena2, _ = self._create_arena("arrow_order2")
        buf2 = arena2.alloc_array(1, (3,), dtype=np.float64)
        buf2.as_numpy()[:] = [1.25, 2.5, 3.75]
        exp2 = export_arrow_c_data(buf2)
        del buf2
        arena2.close()
        gc.collect()

        exp2.schema.release(ctypes.byref(exp2.schema))
        self.assertFalse(bool(exp2.schema.release))
        self.assertTrue(bool(exp2.array.release))
        self.assertFalse(exp2.released)
        self.assertEqual(arena2._lease._live_views, 1)

        exp2.array.release(ctypes.byref(exp2.array))
        self.assertTrue(exp2.released)
        self.assertEqual(arena2._lease._live_views, 0)
        self.assertIsNone(arena2._lease._ptr)

    def test_arrow_move_semantics_and_gc_fallback(self) -> None:
        # Simulate C consumer moving ArrowSchema/ArrowArray by value before dropping ArrowExport.
        arena, _ = self._create_arena("arrow_move")
        buf = arena.alloc_array(1, (4,), dtype=np.int64)
        buf.as_numpy()[:] = [100, 200, 300, 400]
        exp = export_arrow_c_data(buf)

        moved_schema = ArrowSchema.from_buffer_copy(exp.schema)
        moved_array = ArrowArray.from_buffer_copy(exp.array)
        exp.schema.release = _NULL_ARROW_SCHEMA_RELEASE
        exp.array.release = _NULL_ARROW_ARRAY_RELEASE

        del exp, buf
        arena.close()
        gc.collect()

        # Lease must stay pinned until BOTH moved structs invoke their release callbacks.
        self.assertEqual(arena._lease._live_views, 1)
        self.assertIsNotNone(arena._lease._ptr)
        self.assertEqual(
            list((ctypes.c_int64 * 4).from_address(moved_array.buffers[1])),
            [100, 200, 300, 400],
        )

        moved_array.release(ctypes.byref(moved_array))
        self.assertEqual(arena._lease._live_views, 1)
        moved_schema.release(ctypes.byref(moved_schema))
        self.assertEqual(arena._lease._live_views, 0)
        self.assertIsNone(arena._lease._ptr)

        # Unreleased ArrowExport dropped to GC must also release the lease cleanly.
        arena_gc, _ = self._create_arena("arrow_gc")
        buf_gc = arena_gc.alloc_array(1, (4,), dtype=np.float32)
        exp_gc = export_arrow_c_data(buf_gc)
        del buf_gc
        arena_gc.close()
        self.assertEqual(arena_gc._lease._live_views, 1)
        del exp_gc
        gc.collect()
        self.assertEqual(arena_gc._lease._live_views, 0)
        self.assertIsNone(arena_gc._lease._ptr)

    def test_arrow_invalid_layouts_and_errors(self) -> None:
        arena, _ = self._create_arena("arrow_err")
        lib = get_lib()

        # 2-D and 3-D ND buffers rejected.
        nd2 = arena.alloc_array(1, (2, 3), dtype=np.float64)
        with self.assertRaises(InvalidArgumentError):
            export_arrow_c_data(nd2)
        arena.release(nd2, 1)

        nd3 = arena.alloc_array(1, (2, 2, 2), dtype=np.int32)
        with self.assertRaises(InvalidArgumentError):
            export_arrow_c_data(nd3)
        arena.release(nd3, 1)

        # 0-D scalar typed buffer rejected.
        scalar = arena.alloc_array(1, (), dtype=np.float64)
        with self.assertRaises(InvalidArgumentError):
            export_arrow_c_data(scalar)
        arena.release(scalar, 1)

        # Misaligned raw bytes typed as INT32 rejected.
        misaligned = arena.alloc_bytes(1, 10, dtype=DType.INT32)
        with self.assertRaises(InvalidArgumentError):
            export_arrow_c_data(misaligned)
        arena.release(misaligned, 1)

        # Non-contiguous 1-D strided buffer (stride=8 for INT32) rejected.
        c_shape = ffi.new("int64_t[4]", [3, 0, 0, 0])
        c_strides = ffi.new("int64_t[4]", [8, 0, 0, 0])
        out_slot = ffi.new("uint32_t*")
        out_gen = ffi.new("uint32_t*")
        rc = lib.pd_buf_alloc(
            arena._ensure_open(),
            1,
            int(Runtime.PYTHON),
            24,
            int(DType.INT32),
            1,
            c_shape,
            c_strides,
            out_slot,
            out_gen,
        )
        self.assertEqual(rc, Status.OK)
        non_contig = arena.open_buffer(int(out_slot[0]), int(out_gen[0]), acquire=False)
        with self.assertRaises(InvalidArgumentError):
            export_arrow_c_data(non_contig)
        arena.release(non_contig, 1)

        # Non-BufferHandle, stale generation, and closed arena.
        with self.assertRaises(InvalidArgumentError):
            export_arrow_c_data("bad")  # type: ignore[arg-type]

        buf = arena.alloc_array(1, (4,), dtype=np.int32)
        arena.release(buf, 1)
        with self.assertRaises(StaleGenerationError):
            export_arrow_c_data(buf)

        buf_closed = arena.alloc_array(1, (4,), dtype=np.int32)
        self.assertEqual(arena._lease._live_views, 0)
        arena.close()
        with self.assertRaises(PolyDetError):
            export_arrow_c_data(buf_closed)
        self.assertEqual(arena._lease._live_views, 0)

    def test_200_export_release_cycles_zero_leaks(self) -> None:
        arena, _ = self._create_arena("cycles_200")
        buf = arena.alloc_array(1, (16,), dtype=np.int64)
        buf.as_numpy()[:] = np.arange(16, dtype=np.int64)

        for i in range(200):
            exp = export_arrow_c_data(buf)
            self.assertEqual(exp.array.buffers[1], buf.data_address)
            if i % 2 == 0:
                exp.release()
            else:
                exp.array.release(ctypes.byref(exp.array))
                exp.schema.release(ctypes.byref(exp.schema))
            self.assertTrue(exp.released)

        for i in range(200):
            if i % 2 == 0:
                np_dl = np.from_dlpack(DLPackBuffer(buf))
                self.assertEqual(np_dl.__array_interface__["data"][0], buf.data_address)
                del np_dl
            else:
                cap = export_dlpack(buf)
                del cap

        gc.collect()
        self.assertEqual(arena._lease._live_views, 0)
        self.assertEqual(len(_ARROW_REGISTRY), 0)
        self.assertEqual(len(_DLPACK_REGISTRY), 0)

        arena.release(buf, 1)
        arena.close()
        self.assertIsNone(arena._lease._ptr)


if __name__ == "__main__":
    unittest.main()

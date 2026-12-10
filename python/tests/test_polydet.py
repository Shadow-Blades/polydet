"""Comprehensive unit tests for PolyDet Python CFFI + NumPy bindings."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from polydet import (
    AlreadyExistsError,
    Arena,
    ArenaEmptyError,
    BusyError,
    CausalOrderError,
    CorruptDataError,
    DType,
    InvalidArgumentError,
    NotFoundError,
    Op,
    OutOfMemoryError,
    PolyDetError,
    PolyDetIOError,
    PolyDetOverflowError,
    Runtime,
    SlotState,
    StaleGenerationError,
    Status,
    crc32c,
    replay_trace_file,
    resolve_library_path,
    verify_arena,
    verify_trace_file,
)
from polydet._ffi import ERROR_MAP, default_library_path, ffi

SANDBOX_DIR = Path("/dev/shm/polydet_1gb_test_sandbox")
MAX_TEST_ARENA_BYTES = 16 * 1024 * 1024  # 16 MiB strict cap


class TestFFISchemaAndErrors(unittest.TestCase):
    """Verify CFFI ABI layout, library search order, and error mapping."""

    def test_struct_sizes_match_c_abi(self) -> None:
        self.assertEqual(ffi.sizeof("pd_buf_desc_t"), 112)
        self.assertEqual(ffi.sizeof("pd_event_t"), 128)
        self.assertEqual(ffi.sizeof("pd_arena_stats_t"), 80)
        self.assertEqual(ffi.sizeof("pd_verify_report_t"), 168)

    def test_error_hierarchy_completeness(self) -> None:
        expected = {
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
        for code, exc_cls in expected.items():
            self.assertIs(ERROR_MAP[code], exc_cls)
            self.assertTrue(issubclass(exc_cls, PolyDetError))

    def test_library_search_order(self) -> None:
        prev = os.environ.get("POLYDET_LIB")
        try:
            os.environ["POLYDET_LIB"] = "/tmp/custom_polydet_override.so"
            self.assertEqual(
                resolve_library_path(),
                Path("/tmp/custom_polydet_override.so").resolve(),
            )
            os.environ.pop("POLYDET_LIB", None)
            self.assertEqual(resolve_library_path(), default_library_path())
        finally:
            if prev is not None:
                os.environ["POLYDET_LIB"] = prev
            else:
                os.environ.pop("POLYDET_LIB", None)


class TestPolyDetArena(unittest.TestCase):
    """Live shared-memory integration tests against build/libpolydet.so."""

    _counter = 0

    def setUp(self) -> None:
        SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
        self._arenas: list[Arena] = []
        self._arena_paths: list[Path] = []
        self._temp_files: list[Path] = []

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
        for tpath in reversed(self._temp_files):
            try:
                tpath.unlink(missing_ok=True)
            except Exception:
                pass

    def _new_arena_path(self, label: str) -> Path:
        TestPolyDetArena._counter += 1
        path = SANDBOX_DIR / f"py_test_{os.getpid()}_{TestPolyDetArena._counter}_{label}.pd"
        path.unlink(missing_ok=True)
        self._arena_paths.append(path)
        return path

    def _new_trace_path(self, label: str) -> Path:
        TestPolyDetArena._counter += 1
        path = SANDBOX_DIR / f"py_test_{os.getpid()}_{TestPolyDetArena._counter}_{label}.pdtr"
        path.unlink(missing_ok=True)
        self._temp_files.append(path)
        return path

    def _create_arena(
        self,
        label: str,
        arena_bytes: int = 4 * 1024 * 1024,
        ring_capacity: int = 128,
        seed: int = 0x12345678,
    ) -> tuple[Arena, Path]:
        self.assertLessEqual(arena_bytes, MAX_TEST_ARENA_BYTES)
        path = self._new_arena_path(label)
        arena = Arena.create(path, arena_bytes=arena_bytes, ring_capacity=ring_capacity, seed=seed)
        self._arenas.append(arena)
        return arena, path

    def test_arena_lifecycle_context_manager_and_stats(self) -> None:
        path = self._new_arena_path("lifecycle")
        arena_size = 4 * 1024 * 1024
        with Arena.create(path, arena_bytes=arena_size, ring_capacity=128, seed=0xCAFEBABE) as arena:
            arena.register_actor(1, Runtime.PYTHON)
            arena.register_actor(2, Runtime.C)
            st = arena.stats()
            self.assertEqual(st.arena_bytes, arena_size)
            self.assertEqual(st.seed, 0xCAFEBABE)
            self.assertGreaterEqual(st.ring_capacity, 128)
            self.assertGreater(st.data_capacity, 0)
            self.assertEqual(st.free_bytes, st.data_capacity)
            self.assertEqual(st.active_slots, 0)
            self.assertGreaterEqual(st.total_events, 1)
            self.assertTrue(arena.verify_heap())

            with Arena.open(path) as opened:
                st2 = opened.stats()
                self.assertEqual(st2.arena_bytes, arena_size)
                self.assertEqual(st2.seed, 0xCAFEBABE)

        self.assertTrue(arena.is_closed)
        with self.assertRaises(PolyDetError):
            arena.stats()

        with self.assertRaises(NotFoundError):
            Arena.open(SANDBOX_DIR / f"nonexistent_{os.getpid()}.pd")

    def test_zero_copy_numpy_mutation_and_multi_handle_visibility(self) -> None:
        arena, path = self._create_arena("zerocopy", arena_bytes=4 * 1024 * 1024)
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.PYTHON)

        buf = arena.alloc_array(actor_id=1, shape=(4, 5), dtype=np.float64)
        arr = buf.as_numpy()
        mv = buf.as_memoryview()

        self.assertEqual(arr.shape, (4, 5))
        self.assertEqual(arr.dtype, np.float64)
        self.assertTrue(arr.flags.writeable)
        self.assertFalse(arr.flags.owndata)
        self.assertFalse(mv.readonly)
        self.assertEqual(arr.__array_interface__["data"][0], buf.data_address)

        expected = np.arange(20, dtype=np.float64).reshape(4, 5) * 2.25 + 0.5
        arr[:] = expected

        # Mutating arr must immediately mutate the shared memoryview without copying
        mv_view = np.frombuffer(mv, dtype=np.float64).reshape(4, 5)
        np.testing.assert_array_equal(mv_view, expected)
        self.assertEqual(crc32c(mv), buf.crc32c())

        # Second handle in the same Arena sees exact same pointer and mutations
        buf_same = arena.open_buffer(buf.slot_id, buf.generation)
        arr_same = buf_same.as_numpy()
        self.assertEqual(arr_same.__array_interface__["data"][0], buf.data_address)
        arr_same[2, 3] = -99.75
        self.assertEqual(arr[2, 3], -99.75)

        # Second Arena.open mapping (independent mmap virtual address) sees live writes
        with Arena.open(path) as arena2:
            buf_other = arena2.open_buffer(buf.slot_id, buf.generation)
            arr_other = buf_other.as_numpy()
            self.assertEqual(arr_other[2, 3], -99.75)
            arr[0, 1] = 1234.5
            self.assertEqual(arr_other[0, 1], 1234.5)
            arena2.release(buf_other, actor_id=2)

        arena.release(buf_same, actor_id=2)
        arena.release(buf, actor_id=1)
        self.assertTrue(arena.verify_heap())

    def test_alloc_bytes_and_supported_dtypes(self) -> None:
        arena, _ = self._create_arena("dtypes", arena_bytes=4 * 1024 * 1024)
        arena.register_actor(1, Runtime.PYTHON)

        raw = arena.alloc_bytes(1, 64)
        mv = raw.as_memoryview()
        self.assertEqual(len(mv), 64)
        mv[:4] = b"PDET"
        self.assertEqual(bytes(raw.as_numpy()[:4]), b"PDET")
        arena.release(raw, 1)

        cases = [
            ((3, 4), np.uint8, DType.UINT8),
            ((2, 3), np.int32, DType.INT32),
            ((5,), np.int64, DType.INT64),
            ((2, 2, 3), np.float32, DType.FLOAT32),
            ((3, 3), np.float64, DType.FLOAT64),
        ]
        for shape, np_dt, pd_dt in cases:
            h = arena.alloc_array(1, shape, dtype=np_dt)
            self.assertEqual(h.dtype, pd_dt)
            a = h.as_numpy()
            self.assertEqual(a.shape, shape)
            self.assertEqual(a.dtype, np.dtype(np_dt))
            a[:] = np.arange(a.size, dtype=np_dt).reshape(shape)
            self.assertEqual(h.crc32c(), crc32c(a))
            arena.release(h, 1)

        self.assertTrue(arena.verify_heap())

    def test_refcount_and_stale_generation_error(self) -> None:
        arena, _ = self._create_arena("refcount", arena_bytes=4 * 1024 * 1024)
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.PYTHON)

        buf1 = arena.alloc_array(1, (8,), dtype=np.int32)
        self.assertEqual(buf1.info().refcount, 1)
        self.assertEqual(buf1.info().state, SlotState.ALLOCATED)

        buf2 = arena.open_buffer(buf1.slot_id, buf1.generation)
        self.assertEqual(buf1.info().refcount, 2)
        buf2.as_numpy()[:] = np.arange(8, dtype=np.int32)

        pub_seq, _ = arena.publish(buf1, actor_id=1, tag="ref_test")
        self.assertEqual(buf1.info().state, SlotState.PUBLISHED)

        # Release first ref: buffer remains live while buf2 holds second ref
        arena.release(buf1, actor_id=1, prev_causal_seq=pub_seq)
        self.assertEqual(buf2.info().refcount, 1)
        np.testing.assert_array_equal(buf2.as_numpy(), np.arange(8, dtype=np.int32))

        # Release final ref: slot transitions to FREE
        arena.release(buf2, actor_id=2, prev_causal_seq=pub_seq)
        desc_after = arena.buf_info(buf1.slot_id)
        self.assertEqual(desc_after.refcount, 0)
        self.assertEqual(desc_after.state, SlotState.FREE)
        self.assertEqual(arena.stats().active_slots, 0)

        with self.assertRaises(StaleGenerationError):
            arena.open_buffer(buf1.slot_id, buf1.generation)
        with self.assertRaises(StaleGenerationError):
            buf1.as_numpy()
        with self.assertRaises(StaleGenerationError):
            buf1.as_memoryview()
        with self.assertRaises(StaleGenerationError):
            arena.release(buf1, actor_id=1)
        with self.assertRaises(StaleGenerationError):
            arena.verify_crc(buf1.slot_id, buf1.generation, 0)

        # Reallocate a slot and verify old generation still raises StaleGenerationError
        buf_new = arena.alloc_bytes(1, 64)
        if buf_new.slot_id == buf1.slot_id:
            self.assertNotEqual(buf_new.generation, buf1.generation)
            with self.assertRaises(StaleGenerationError):
                arena.open_buffer(buf1.slot_id, buf1.generation)
        arena.release(buf_new, actor_id=1)

    def test_crc32c_bit_flip_raises_corrupt_data_error(self) -> None:
        arena, _ = self._create_arena("crc_flip", arena_bytes=4 * 1024 * 1024)
        arena.register_actor(1, Runtime.PYTHON)

        buf = arena.alloc_bytes(1, 128)
        mv = buf.as_memoryview()
        mv[:] = bytes((i * 7 + 3) & 0xFF for i in range(128))
        expected_crc = crc32c(mv)
        self.assertEqual(expected_crc, buf.crc32c())

        seq, _ = arena.publish(buf, actor_id=1, tag="crc_payload")
        ev = arena.read_event(seq)
        self.assertEqual(ev.payload_crc32c, expected_crc)
        self.assertTrue(arena.verify_crc(buf.slot_id, buf.generation, expected_crc))
        self.assertTrue(verify_arena(arena).ok)

        # Flip 1 bit directly in shared memory payload
        mv[42] ^= 0x01

        with self.assertRaises(CorruptDataError):
            arena.verify_crc(buf.slot_id, buf.generation, expected_crc)

        report = verify_arena(arena)
        self.assertFalse(report.ok)
        self.assertEqual(report.status, Status.ERR_CORRUPT)
        with self.assertRaises(CorruptDataError):
            report.raise_for_status()
        with self.assertRaises(CorruptDataError):
            verify_arena(arena, raise_on_error=True)

    def test_causal_chain_consume_next_and_empty_error(self) -> None:
        arena, _ = self._create_arena("causal", arena_bytes=4 * 1024 * 1024)
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.PYTHON)

        # Drain initial events (e.g. ARENA_INIT) to reach empty tail
        cursor = 0
        while True:
            cursor, ev = arena.consume_next(2, cursor_seq=cursor)
            if ev is None:
                break

        next_cursor, empty_ev = arena.consume_next(2, cursor_seq=cursor)
        self.assertIsNone(empty_ev)
        self.assertEqual(next_cursor, cursor)
        with self.assertRaises(ArenaEmptyError):
            arena.consume_next(2, cursor_seq=cursor, raise_on_empty=True)

        b1 = arena.alloc_array(1, (4,), dtype=np.float64)
        b1.as_numpy()[:] = [1.0, 2.0, 3.0, 4.0]
        seq1, ts1 = arena.publish(b1, actor_id=1, tag="stage1", meta=(11, 22))

        found_ev = None
        while True:
            cursor, ev = arena.consume_next(2, cursor_seq=cursor)
            if ev is None:
                break
            if ev.seq == seq1:
                found_ev = ev

        self.assertIsNotNone(found_ev)
        assert found_ev is not None
        self.assertEqual(found_ev.op, Op.BUF_PUBLISH)
        self.assertEqual(found_ev.lamport_ts, ts1)
        self.assertEqual(found_ev.actor_id, 1)
        self.assertEqual(found_ev.runtime, Runtime.PYTHON)
        self.assertEqual(found_ev.tag, "stage1")
        self.assertEqual(found_ev.meta, (11, 22))
        self.assertEqual(found_ev.slot_id, b1.slot_id)
        self.assertEqual(found_ev.generation, b1.generation)

        b2 = arena.alloc_array(2, (4,), dtype=np.float64)
        b2.as_numpy()[:] = b1.as_numpy() * 3.0
        seq2, ts2 = arena.publish(
            b2,
            actor_id=2,
            tag="stage2",
            prev_causal_seq=seq1,
            meta=(33, 44),
        )
        self.assertGreater(seq2, seq1)
        self.assertGreater(ts2, ts1)
        ev2 = arena.read_event(seq2)
        self.assertEqual(ev2.prev_causal_seq, seq1)

        # Invalid future/non-existent prev_causal_seq must fail with CausalOrderError
        b_bad = arena.alloc_bytes(1, 32)
        with self.assertRaises(CausalOrderError):
            arena.publish(b_bad, actor_id=1, prev_causal_seq=999999)
        arena.release(b_bad, actor_id=1)

        report = verify_arena(arena)
        self.assertTrue(report.ok, msg=report.message)
        self.assertGreaterEqual(report.causal_edges_checked, 1)

        arena.release(b1, actor_id=1, prev_causal_seq=seq2)
        arena.release(b2, actor_id=2, prev_causal_seq=seq2)

    def test_trace_export_verify_and_replay_parity(self) -> None:
        arena, _ = self._create_arena("trace_replay", arena_bytes=4 * 1024 * 1024, seed=0xDEADBEEF)
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.PYTHON)

        b1 = arena.alloc_array(1, (6,), dtype=np.float64)
        b1.as_numpy()[:] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        s1, _ = arena.publish(b1, actor_id=1, tag="vec1", meta=(1, 0))

        b2 = arena.alloc_array(2, (6,), dtype=np.float64)
        b2.as_numpy()[:] = b1.as_numpy() + 10.0
        s2, _ = arena.publish(b2, actor_id=2, tag="vec2", prev_causal_seq=s1, meta=(2, s1))

        arena.release(b1, actor_id=1, prev_causal_seq=s2)
        arena.log_event(1, Op.CHECKPOINT, prev_causal_seq=s2, tag="ckpt")

        arena_rep = verify_arena(arena)
        self.assertTrue(arena_rep.ok, msg=arena_rep.message)
        self.assertEqual(arena_rep.event_count, arena.event_count())

        trace_path = self._new_trace_path("valid")
        arena.export_trace(trace_path)
        self.assertTrue(trace_path.is_file())

        file_rep = verify_trace_file(trace_path)
        self.assertTrue(file_rep.ok, msg=file_rep.message)
        self.assertEqual(file_rep.event_count, arena_rep.event_count)
        self.assertEqual(file_rep.final_state_hash, arena_rep.final_state_hash)

        replay_rep = replay_trace_file(trace_path)
        self.assertTrue(replay_rep.ok, msg=replay_rep.message)
        self.assertEqual(replay_rep.replayed_events, arena_rep.event_count)
        self.assertEqual(replay_rep.final_state_hash, arena_rep.final_state_hash)
        self.assertEqual(replay_rep.final_state_hash, arena.stats().state_hash)

        # Corrupt a byte in the last event's state_hash and in trace header; verify CorruptDataError
        corrupt_event_path = self._new_trace_path("corrupt_event")
        raw_trace = bytearray(trace_path.read_bytes())
        # Last 16 bytes of pd_event_t are reserved[16]; [-24:-16] is state_hash
        raw_trace[-20] ^= 0xFF
        corrupt_event_path.write_bytes(raw_trace)

        bad_rep = verify_trace_file(corrupt_event_path)
        self.assertFalse(bad_rep.ok)
        self.assertEqual(bad_rep.status, Status.ERR_CORRUPT)
        with self.assertRaises(CorruptDataError):
            bad_rep.raise_for_status()

        corrupt_hdr_path = self._new_trace_path("corrupt_hdr")
        raw_hdr_trace = bytearray(trace_path.read_bytes())
        raw_hdr_trace[12] ^= 0xFF
        corrupt_hdr_path.write_bytes(raw_hdr_trace)
        with self.assertRaises(CorruptDataError):
            verify_trace_file(corrupt_hdr_path, raise_on_error=True)

        arena.release(b2, actor_id=2, prev_causal_seq=s2)

    def test_out_of_memory_error(self) -> None:
        arena, _ = self._create_arena("oom", arena_bytes=2 * 1024 * 1024)
        arena.register_actor(1, Runtime.PYTHON)
        with self.assertRaises(OutOfMemoryError):
            arena.alloc_bytes(1, 8 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()

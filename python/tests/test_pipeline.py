"""Multi-process integration and backpressure tests for polydet.pipeline."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from polydet import (
    Arena,
    CorruptDataError,
    Op,
    OutOfMemoryError,
    Runtime,
    verify_arena,
)
from polydet.pipeline import (
    INVALID_SLOT_ID,
    PipelineWorker,
    RequestGateway,
    RequestPipeline,
    SlotToken,
    StageSpec,
)

# Top-level picklable transform functions for multiprocessing 'spawn' workers.


def stage1_normalize_alloc(arr: np.ndarray, token: SlotToken) -> np.ndarray:
    """Stage 1 (new output slot): z-score normalize tensor."""
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    denom = std if std > 0.0 else 1.0
    return (arr - mean) / denom


def stage2_scale_bias_alloc(arr: np.ndarray, token: SlotToken) -> np.ndarray:
    """Stage 2 (new output slot): apply affine scale + bias."""
    return arr * 3.5 - 1.25


def stage1_normalize_inplace(arr: np.ndarray, token: SlotToken) -> None:
    """Stage 1 (in-place mutation): z-score normalize tensor directly in shared memory."""
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    arr -= mean
    if std > 0.0:
        arr /= std
    return None


def stage2_scale_bias_inplace(arr: np.ndarray, token: SlotToken) -> None:
    """Stage 2 (in-place mutation): apply affine scale + bias directly in shared memory."""
    arr *= 3.5
    arr -= 1.25
    return None


def expected_transform(arr: np.ndarray) -> np.ndarray:
    """Reference float64 computation for Stage1(normalize) -> Stage2(scale+bias)."""
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    denom = std if std > 0.0 else 1.0
    norm = (arr - mean) / denom
    return norm * 3.5 - 1.25


def _new_tempdir() -> tempfile.TemporaryDirectory[str]:
    shm = Path("/dev/shm")
    base = str(shm) if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK) else None
    return tempfile.TemporaryDirectory(prefix="polydet_pipe_test_", dir=base)


class TestSlotToken(unittest.TestCase):
    """Binary layout and validation tests for 24-byte SlotToken frames."""

    def test_pack_unpack_roundtrip_and_bounds(self) -> None:
        self.assertEqual(SlotToken.SIZE, 24)
        self.assertEqual(SlotToken.STRUCT.format, "<IIQII")

        tok = SlotToken(
            slot_id=42,
            generation=7,
            seq=(1 << 40) + 12345,
            crc32c=0xDEADBEEF,
            request_id=999,
        )
        raw = tok.pack()
        self.assertEqual(len(raw), 24)
        unpacked = SlotToken.unpack(raw)
        self.assertEqual(unpacked, tok)
        self.assertFalse(unpacked.is_error)

        max_tok = SlotToken(
            slot_id=0xFFFFFFFF,
            generation=0xFFFFFFFF,
            seq=0xFFFFFFFFFFFFFFFF,
            crc32c=0xFFFFFFFF,
            request_id=0xFFFFFFFF,
        )
        self.assertEqual(SlotToken.unpack(max_tok.pack()), max_tok)

        with self.assertRaises(ValueError):
            SlotToken.unpack(b"\x00" * 23)
        with self.assertRaises(ValueError):
            SlotToken(slot_id=-1, generation=1, seq=1, crc32c=0, request_id=1)
        with self.assertRaises(ValueError):
            SlotToken(slot_id=0, generation=1, seq=1 << 64, crc32c=0, request_id=1)

    def test_error_sentinel_token(self) -> None:
        err_tok = SlotToken.error(request_id=17, status=-7, seq=55)
        self.assertEqual(len(err_tok.pack()), 24)
        restored = SlotToken.unpack(err_tok.pack())
        self.assertTrue(restored.is_error)
        self.assertEqual(restored.slot_id, INVALID_SLOT_ID)
        self.assertEqual(restored.generation, 0)
        self.assertEqual(restored.request_id, 17)
        self.assertEqual(restored.seq, 55)
        self.assertEqual(restored.error_status, -7)


class TestMultiProcessPipeline(unittest.TestCase):
    """End-to-end 3-process zero-copy pipeline, backpressure, CRC, and teardown tests."""

    def test_three_process_pipeline_alloc_mode_and_causal_chain(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "pipeline_alloc.pd"
            arena = Arena.create(arena_path, arena_bytes=2 * 1024 * 1024, ring_capacity=256, seed=101)
            try:
                stages = [
                    StageSpec(name="normalize", fn=stage1_normalize_alloc, actor_id=2),
                    StageSpec(name="scale_bias", fn=stage2_scale_bias_alloc, actor_id=3),
                ]
                with RequestPipeline(arena, stages, gateway_actor_id=1) as pipe:
                    pids = pipe.worker_pids
                    self.assertEqual(len(pids), 2)
                    self.assertIsNotNone(pids[0])
                    self.assertIsNotNone(pids[1])
                    self.assertNotEqual(pids[0], os.getpid())
                    self.assertNotEqual(pids[1], os.getpid())
                    self.assertNotEqual(pids[0], pids[1])

                    rng = np.random.default_rng(2026)
                    for i in range(6):
                        tensor = rng.normal(loc=10.0 * (i + 1), scale=3.0 + i, size=(16, 32)).astype(
                            np.float64
                        )
                        req_tok = pipe.submit(tensor, tag=f"req_{i}")
                        resp = pipe.await_response(req_tok.request_id)
                        self.assertTrue(resp.released)
                        self.assertEqual(resp.request_id, req_tok.request_id)

                        expected = expected_transform(tensor)
                        np.testing.assert_array_equal(resp.array, expected)

                        # Verify causal chain links: Gateway -> Stage1 -> Stage2
                        ev2 = arena.read_event(resp.token.seq)
                        self.assertEqual(ev2.op, Op.BUF_PUBLISH)
                        self.assertEqual(ev2.actor_id, 3)
                        self.assertGreater(ev2.prev_causal_seq, req_tok.seq)

                        ev1 = arena.read_event(ev2.prev_causal_seq)
                        self.assertEqual(ev1.op, Op.BUF_PUBLISH)
                        self.assertEqual(ev1.actor_id, 2)
                        self.assertEqual(ev1.prev_causal_seq, req_tok.seq)

                        ev0 = arena.read_event(req_tok.seq)
                        self.assertEqual(ev0.op, Op.BUF_PUBLISH)
                        self.assertEqual(ev0.actor_id, 1)
                        self.assertEqual(ev0.prev_causal_seq, 0)

                        self.assertLess(ev0.lamport_ts, ev1.lamport_ts)
                        self.assertLess(ev1.lamport_ts, ev2.lamport_ts)

                for w in pipe.workers:
                    self.assertEqual(w.exitcode, 0)

                report = verify_arena(arena, raise_on_error=True)
                self.assertTrue(report.ok, msg=report.message)
                self.assertTrue(arena.verify_heap())
                stats = arena.stats()
                self.assertEqual(stats.active_slots, 0)
                self.assertEqual(stats.data_used, 0)
            finally:
                arena.close()
                Arena.unlink(arena_path)

        self.assertFalse(tmp_path.exists())

    def test_three_process_pipeline_inplace_mode_and_zerocopy_borrow(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "pipeline_inplace.pd"
            arena = Arena.create(arena_path, arena_bytes=2 * 1024 * 1024, ring_capacity=256, seed=202)
            try:
                stages = [
                    StageSpec(name="norm_ip", fn=stage1_normalize_inplace, actor_id=2),
                    StageSpec(name="sb_ip", fn=stage2_scale_bias_inplace, actor_id=3),
                ]
                with RequestPipeline(
                    arena,
                    stages,
                    gateway_actor_id=1,
                    materialize_responses=False,
                ) as pipe:
                    x = np.linspace(-5.0, 25.0, 128, dtype=np.float64).reshape(8, 16)
                    req_tok = pipe.submit(x, tag="inplace_req")

                    with pipe.borrow_response(req_tok.request_id) as resp:
                        # In-place pipeline keeps exact same slot_id & generation across all 3 processes
                        self.assertEqual(resp.token.slot_id, req_tok.slot_id)
                        self.assertEqual(resp.token.generation, req_tok.generation)
                        self.assertFalse(resp.array.flags.owndata)

                        probe = arena.open_buffer(resp.token.slot_id, resp.token.generation, acquire=False)
                        self.assertEqual(resp.array.__array_interface__["data"][0], probe.data_address)
                        del probe

                        expected = np.array(x, copy=True)
                        stage1_normalize_inplace(expected, req_tok)
                        stage2_scale_bias_inplace(expected, req_tok)
                        np.testing.assert_array_equal(resp.array, expected)

                        ev2 = arena.read_event(resp.token.seq)
                        ev1 = arena.read_event(ev2.prev_causal_seq)
                        self.assertEqual(ev2.actor_id, 3)
                        self.assertEqual(ev1.actor_id, 2)
                        self.assertEqual(ev1.prev_causal_seq, req_tok.seq)

                    self.assertTrue(resp.released)

                report = verify_arena(arena, raise_on_error=True)
                self.assertTrue(report.ok, msg=report.message)
                self.assertEqual(arena.stats().active_slots, 0)
                self.assertEqual(arena.stats().data_used, 0)
            finally:
                arena.close()
                Arena.unlink(arena_path)

        self.assertFalse(tmp_path.exists())

    def test_backpressure_1mib_arena_40_requests_64kib_inflight_and_sequential(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "backpressure_1mib.pd"
            # 1 MiB arena with ring_capacity=512 yields ~510.8 KiB data capacity (~7 slots of 64 KiB).
            arena = Arena.create(arena_path, arena_bytes=1024 * 1024, ring_capacity=512, seed=303)
            try:
                stages = [
                    StageSpec(name="norm", fn=stage1_normalize_alloc, actor_id=2, alloc_timeout=15.0),
                    StageSpec(name="sb", fn=stage2_scale_bias_alloc, actor_id=3, alloc_timeout=15.0),
                ]
                with RequestPipeline(
                    arena,
                    stages,
                    gateway_actor_id=1,
                    alloc_timeout=15.0,
                    response_timeout=15.0,
                ) as pipe:
                    rng = np.random.default_rng(77)
                    # 40 x 64 KiB (8192 float64 elements = 65,536 bytes each) = 2.5 MiB total > 1 MiB arena
                    inputs = [
                        rng.uniform(-100.0, 100.0, size=(8192,)).astype(np.float64)
                        for _ in range(40)
                    ]

                    # 1. Burst all 40 in-flight concurrently from producer thread while consumer awaits
                    tokens: list[SlotToken] = []
                    submit_errors: list[BaseException] = []
                    results: dict[int, np.ndarray] = {}
                    consume_errors: list[BaseException] = []
                    tokens_ready = threading.Condition()

                    def producer() -> None:
                        try:
                            for idx, arr in enumerate(inputs):
                                tok = pipe.submit(arr, tag=f"bp_{idx}")
                                with tokens_ready:
                                    tokens.append(tok)
                                    tokens_ready.notify_all()
                        except BaseException as exc:  # pragma: no cover - surfaced in test assertion
                            submit_errors.append(exc)
                            with tokens_ready:
                                tokens_ready.notify_all()

                    def consumer() -> None:
                        try:
                            for idx in range(len(inputs)):
                                with tokens_ready:
                                    while len(tokens) <= idx and not submit_errors:
                                        tokens_ready.wait(timeout=0.05)
                                    if submit_errors:
                                        return
                                    tok = tokens[idx]
                                resp = pipe.await_response(tok.request_id)
                                results[tok.request_id] = resp.array
                        except BaseException as exc:  # pragma: no cover - surfaced in test assertion
                            consume_errors.append(exc)

                    t_prod = threading.Thread(target=producer)
                    t_cons = threading.Thread(target=consumer)
                    t_prod.start()
                    t_cons.start()
                    t_prod.join(timeout=30.0)
                    t_cons.join(timeout=30.0)

                    self.assertEqual(submit_errors, [])
                    self.assertEqual(consume_errors, [])
                    self.assertEqual(len(tokens), 40)
                    self.assertEqual(len(results), 40)
                    self.assertGreater(
                        pipe.gateway.backpressure_waits,
                        0,
                        "Expected backpressure retry waits when pushing 40 x 64 KiB requests through 1 MiB arena",
                    )

                    for arr, tok in zip(inputs, tokens):
                        np.testing.assert_array_equal(results[tok.request_id], expected_transform(arr))

                    # 2. Also verify 40 sequential 64 KiB requests succeed cleanly
                    for idx, arr in enumerate(inputs):
                        resp = pipe.request(arr, tag=f"seq_{idx}")
                        np.testing.assert_array_equal(resp.array, expected_transform(arr))

                report = verify_arena(arena, raise_on_error=True)
                self.assertTrue(report.ok, msg=report.message)
                self.assertTrue(arena.verify_heap())
                self.assertEqual(arena.stats().active_slots, 0)
                self.assertEqual(arena.stats().data_used, 0)
            finally:
                arena.close()
                Arena.unlink(arena_path)

        self.assertFalse(tmp_path.exists())

    def test_backpressure_512kib_arena_40_inflight_burst_single_thread(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "backpressure_512kib.pd"
            # 512 KiB arena (ring=64) leaves ~54.8 KiB data capacity -> fits max 3 slots of 16 KiB.
            arena = Arena.create(arena_path, arena_bytes=512 * 1024, ring_capacity=64, seed=404)
            try:
                stages = [
                    StageSpec(name="norm", fn=stage1_normalize_alloc, actor_id=2, alloc_timeout=15.0),
                    StageSpec(name="sb", fn=stage2_scale_bias_alloc, actor_id=3, alloc_timeout=15.0),
                ]
                with RequestPipeline(
                    arena,
                    stages,
                    gateway_actor_id=1,
                    alloc_timeout=15.0,
                    response_timeout=15.0,
                ) as pipe:
                    rng = np.random.default_rng(88)
                    # 40 x 16 KiB (2048 float64s = 16,384 bytes) = 640 KiB total > 54.8 KiB heap
                    inputs = [
                        rng.uniform(-50.0, 50.0, size=(2048,)).astype(np.float64)
                        for _ in range(40)
                    ]
                    tokens = [pipe.submit(arr, tag=f"burst_{i}") for i, arr in enumerate(inputs)]
                    self.assertGreater(pipe.gateway.backpressure_waits, 0)

                    for arr, tok in zip(inputs, tokens):
                        resp = pipe.await_response(tok.request_id)
                        np.testing.assert_array_equal(resp.array, expected_transform(arr))

                report = verify_arena(arena, raise_on_error=True)
                self.assertTrue(report.ok, msg=report.message)
                self.assertEqual(arena.stats().active_slots, 0)
                self.assertEqual(arena.stats().data_used, 0)
            finally:
                arena.close()
                Arena.unlink(arena_path)

        self.assertFalse(tmp_path.exists())

    def test_backpressure_timeout_raises_oom(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "bp_timeout.pd"
            arena = Arena.create(arena_path, arena_bytes=1024 * 1024, ring_capacity=64, seed=505)
            held = []
            try:
                gw = RequestGateway(arena, actor_id=1, alloc_timeout=0.08, poll_interval=0.005)
                try:
                    # Exhaust arena with 64 KiB slots until OOM
                    while True:
                        try:
                            held.append(gw.acquire_request_slot((8192,), np.float64, timeout=0.0))
                        except OutOfMemoryError:
                            break
                    self.assertGreaterEqual(len(held), 1)
                    with self.assertRaises(OutOfMemoryError):
                        gw.acquire_request_slot((8192,), np.float64, timeout=0.08)
                    self.assertGreater(gw.backpressure_waits, 0)
                finally:
                    for b in held:
                        arena.release(b, actor_id=1)
                    gw.close()

                self.assertEqual(arena.stats().active_slots, 0)
                self.assertTrue(verify_arena(arena).ok)
            finally:
                arena.close()
                Arena.unlink(arena_path)

    def test_crc_corruption_detected_inside_worker_stage(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "crc_worker.pd"
            arena = Arena.create(arena_path, arena_bytes=2 * 1024 * 1024, ring_capacity=128, seed=606)
            try:
                stages = [
                    StageSpec(name="norm", fn=stage1_normalize_alloc, actor_id=2, verify_crc=True),
                    StageSpec(name="sb", fn=stage2_scale_bias_alloc, actor_id=3, verify_crc=True),
                ]
                with RequestPipeline(arena, stages, gateway_actor_id=1) as pipe:
                    buf = pipe.gateway.acquire_request_slot((64,), np.float64)
                    arr = buf.as_numpy()
                    arr[:] = np.arange(64, dtype=np.float64)
                    del arr
                    bad_tok = pipe.gateway.publish_slot(buf, tag="will_corrupt")

                    # Corrupt shared-memory payload AFTER publish so CRC32C fails inside Stage 1
                    mv = buf.as_memoryview()
                    mv[25] ^= 0xFF
                    del mv

                    pipe.gateway.send_token(bad_tok)
                    with self.assertRaises(CorruptDataError):
                        pipe.await_response(bad_tok.request_id)

                    # Pipeline and workers must remain healthy and leak-free after rejecting bad payload
                    good_in = np.linspace(1.0, 20.0, 64, dtype=np.float64)
                    good_resp = pipe.request(good_in, tag="after_corrupt")
                    np.testing.assert_array_equal(good_resp.array, expected_transform(good_in))

                report = verify_arena(arena, raise_on_error=True)
                self.assertTrue(report.ok, msg=report.message)
                self.assertEqual(arena.stats().active_slots, 0)
                self.assertEqual(arena.stats().data_used, 0)
            finally:
                arena.close()
                Arena.unlink(arena_path)

        self.assertFalse(tmp_path.exists())

    def test_os_pipe_transport_worker(self) -> None:
        with _new_tempdir() as tmpdir:
            tmp_path = Path(tmpdir)
            arena_path = tmp_path / "pipe_transport.pd"
            arena = Arena.create(arena_path, arena_bytes=2 * 1024 * 1024, ring_capacity=128, seed=707)
            r_in, w_in = os.pipe()
            r_out, w_out = os.pipe()
            try:
                gw = RequestGateway(arena, actor_id=1, out_channel=w_in, in_channel=r_out)
                worker = PipelineWorker(
                    arena_name=arena_path,
                    fn=stage2_scale_bias_alloc,
                    in_channel=r_in,
                    out_channel=w_out,
                    actor_id=2,
                    tag="pipe_stage",
                    mp_context="spawn",
                )
                proc = worker.start()
                try:
                    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
                    resp = gw.request(x, tag="pipe_req")
                    np.testing.assert_array_equal(resp.array, x * 3.5 - 1.25)
                finally:
                    gw.close()
                    exit_code = worker.join(timeout=5.0)
                    self.assertEqual(exit_code, 0)
                    proc.close()

                self.assertTrue(verify_arena(arena, raise_on_error=True).ok)
                self.assertEqual(arena.stats().active_slots, 0)
            finally:
                arena.close()
                Arena.unlink(arena_path)


if __name__ == "__main__":
    unittest.main()

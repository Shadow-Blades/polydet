#!/usr/bin/env python3
"""Cross-runtime Python <-> Ruby integration and adversarial verification tests."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import unittest
import uuid
from pathlib import Path

import numpy as np

from polydet import (
    Arena,
    CausalOrderError,
    CorruptDataError,
    DType,
    InvalidArgumentError,
    Op,
    Runtime,
    replay_trace_file,
    verify_arena,
    verify_trace_file,
)
from polydet._ffi import ffi

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_FOOTPRINT_BYTES = 128 * 1024 * 1024

# Byte offsets verified against include/polydet.h & src/polydet_internal.h
TRACE_HEADER_BYTES = 48
EVENT_STRUCT_BYTES = ffi.sizeof("pd_event_t")
EVENT_OFFSET_LAMPORT_TS = 8
EVENT_OFFSET_PREV_CAUSAL_SEQ = 16
EVENT_OFFSET_STATE_HASH = 104
EVENT_OFFSET_RESERVED = 112


def run_ruby(script: str, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    """Run a Ruby snippet with -Iruby/lib against the built libpolydet.so."""
    env = os.environ.copy()
    env.setdefault("POLYDET_LIB", str(REPO_ROOT / "build" / "libpolydet.so"))
    return subprocess.run(
        ["ruby", "-Iruby/lib", "-e", script, *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def spawn_ruby(script: str, *args: str) -> subprocess.Popen[str]:
    """Spawn a concurrent Ruby worker process with -Iruby/lib."""
    env = os.environ.copy()
    env.setdefault("POLYDET_LIB", str(REPO_ROOT / "build" / "libpolydet.so"))
    return subprocess.Popen(
        ["ruby", "-Iruby/lib", "-e", script, *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def read_proc_rss_bytes(pid: int) -> int:
    """Return VmRSS in bytes for a single process via /proc/<pid>/status."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except OSError:
        return 0
    return 0


def process_tree_rss_bytes(root_pid: int) -> int:
    """Return summed VmRSS in bytes across root_pid and all its live descendants."""
    children_map: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        stat_file = entry / "stat"
        try:
            raw = stat_file.read_text(encoding="utf-8")
            rparen = raw.rfind(")")
            if rparen < 0:
                continue
            fields = raw[rparen + 2 :].split()
            ppid = int(fields[1])
            children_map.setdefault(ppid, []).append(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue

    total = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += read_proc_rss_bytes(pid)
        stack.extend(children_map.get(pid, ()))
    return total


def create_temp_dir(prefix: str = "polydet_test_") -> tempfile.TemporaryDirectory[str]:
    """Create a TemporaryDirectory in /dev/shm when writable, else the default tempdir."""
    shm = Path("/dev/shm")
    base = str(shm) if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK) else None
    return tempfile.TemporaryDirectory(prefix=prefix, dir=base)


def dir_size_bytes(directory: Path) -> int:
    """Return total bytes stored inside directory."""
    if not directory.exists():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


class CrossRuntimeIntegrationTest(unittest.TestCase):
    """End-to-end Python <-> Ruby shared-memory, trace replay, and adversarial tests."""

    def setUp(self) -> None:
        self._tmp_dir = create_temp_dir("polydet_it_")
        self._work_dir = Path(self._tmp_dir.name)
        self._temp_paths: list[Path] = []
        self._open_arenas: list[Arena] = []
        self._child_procs: list[subprocess.Popen[str]] = []

    def tearDown(self) -> None:
        for proc in self._child_procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        for arena in self._open_arenas:
            try:
                arena.close()
            except Exception:
                pass
        for path in reversed(self._temp_paths):
            try:
                Arena.unlink(str(path))
            except Exception:
                path.unlink(missing_ok=True)
        self._tmp_dir.cleanup()

    def _temp_path(self, prefix: str, suffix: str) -> Path:
        token = f"{prefix}_{os.getpid()}_{uuid.uuid4().hex[:8]}{suffix}"
        path = self._work_dir / token
        self._temp_paths.append(path)
        return path

    def _create_arena(
        self,
        prefix: str,
        arena_bytes: int = 16 * 1024 * 1024,
        ring_capacity: int = 1024,
        seed: int = 0xDEADBEEF1234,
    ) -> tuple[Arena, Path]:
        path = self._temp_path(prefix, ".pd")
        arena = Arena.create(str(path), arena_bytes, ring_capacity=ring_capacity, seed=seed)
        self._open_arenas.append(arena)
        return arena, path

    def test_python_ruby_python_zerocopy_tensor_pipeline(self) -> None:
        arena, arena_path = self._create_arena(
            "py_rb_py_pipeline",
            arena_bytes=16 * 1024 * 1024,
            ring_capacity=1024,
            seed=0xDEADBEEF1234,
        )
        trace_path = self._temp_path("py_rb_py_trace", ".pdtr")

        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.RUBY)

        py_buf = arena.alloc_array(1, (64, 64), np.float64, runtime=Runtime.PYTHON)
        py_arr = py_buf.as_numpy()
        self.assertEqual(py_arr.__array_interface__["data"][0], py_buf.data_address)
        expected_in = np.linspace(-12.5, 47.25, 64 * 64, dtype=np.float64).reshape(64, 64)
        py_arr[:] = expected_in
        py_pub_seq, _ = py_buf.publish(actor_id=1, tag="py-tensor-64x64")

        ruby_worker = r"""
require "json"
require "polydet"

arena_path = ARGV[0]
expected_seq = Integer(ARGV[1])

PolyDet::Arena.open(arena_path) do |arena|
  ev = nil
  while (candidate = arena.try_consume_next(2))
    if candidate.seq == expected_seq
      ev = candidate
      break
    end
  end
  raise "did not find publish seq=#{expected_seq}" if ev.nil?
  raise "unexpected op #{ev.op}" unless ev.op == PolyDet::Op::BUF_PUBLISH

  py_view = arena.acquire(ev.slot_id, ev.generation)
  arena.verify_crc(ev.slot_id, ev.generation, ev.payload_crc32c)

  consume_rec = arena.log_event(
    actor_id: 2,
    runtime: PolyDet::Runtime::RUBY,
    op: PolyDet::Op::BUF_CONSUME,
    slot_id: ev.slot_id,
    generation: ev.generation,
    prev_causal_seq: ev.seq,
    tag: "rb-consumed"
  )

  vals = py_view.read_float64_array
  raise "expected 4096 float64s, got #{vals.length}" unless vals.length == 4096

  out_vals = vals.map { |x| 2.0 * x + 1.0 }
  rb_buf = arena.alloc_float64([64, 64], actor_id: 2, runtime: PolyDet::Runtime::RUBY)
  rb_buf.write_float64_array(out_vals)
  rb_pub = rb_buf.publish(
    actor_id: 2,
    runtime: PolyDet::Runtime::RUBY,
    prev_causal_seq: consume_rec.seq,
    tag: "rb-tensor-2x+1"
  )

  py_view.release(actor_id: 2, runtime: PolyDet::Runtime::RUBY, prev_causal_seq: rb_pub.seq)
  arena.verify_heap
  puts JSON.generate(seq: rb_pub.seq, lamport_ts: rb_pub.lamport_ts, slot_id: rb_buf.slot_id)
end
"""
        proc = run_ruby(ruby_worker, str(arena_path), str(py_pub_seq))
        self.assertEqual(
            proc.returncode,
            0,
            f"Ruby worker failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        rb_info = json.loads(proc.stdout.strip())

        cursor = py_pub_seq
        rb_ev = None
        while True:
            cursor, candidate = arena.consume_next(1, cursor, runtime=Runtime.PYTHON)
            if candidate is None:
                break
            if candidate.op == Op.BUF_PUBLISH and candidate.actor_id == 2:
                rb_ev = candidate
                break

        self.assertIsNotNone(rb_ev)
        assert rb_ev is not None
        self.assertEqual(rb_ev.seq, rb_info["seq"])
        self.assertEqual(rb_ev.payload_bytes, 64 * 64 * 8)

        rb_buf = arena.open_buffer(rb_ev.slot_id, rb_ev.generation, acquire=False)
        self.assertTrue(rb_buf.verify_crc(rb_ev.payload_crc32c))

        rb_arr = rb_buf.as_numpy()
        self.assertEqual(rb_arr.__array_interface__["data"][0], rb_buf.data_address)
        self.assertEqual(rb_arr.shape, (64, 64))
        self.assertEqual(rb_arr.dtype, np.float64)
        expected_out = 2.0 * expected_in + 1.0
        self.assertTrue(
            np.array_equal(rb_arr, expected_out),
            "Ruby 2*x+1 output tensor did not match Python bit-for-bit",
        )

        consume_seq, _ = arena.log_event(
            actor_id=1,
            op=Op.BUF_CONSUME,
            slot_id=rb_ev.slot_id,
            generation=rb_ev.generation,
            prev_causal_seq=rb_ev.seq,
            tag="py-consumed",
            runtime=Runtime.PYTHON,
        )
        rel_py_seq = arena.release(py_buf, actor_id=1, prev_causal_seq=consume_seq)
        arena.release(rb_buf, actor_id=1, prev_causal_seq=rel_py_seq)

        self.assertTrue(arena.verify_heap())
        st = arena.stats()
        self.assertEqual(st.active_slots, 0)
        self.assertEqual(st.data_used, 0)

        arena_rep = verify_arena(arena, raise_on_error=True)
        self.assertTrue(arena_rep.ok)

        arena.export_trace(str(trace_path))
        py_verify = verify_trace_file(str(trace_path), raise_on_error=True)
        py_replay = replay_trace_file(str(trace_path), raise_on_error=True)
        self.assertTrue(py_verify.ok)
        self.assertTrue(py_replay.ok)
        self.assertEqual(py_replay.final_state_hash, st.state_hash)

        ruby_replay_script = r"""
require "json"
require "polydet"

trace_path = ARGV[0]
vr = PolyDet.verify_trace_file(trace_path)
rr = PolyDet.replay_trace_file(trace_path)
raise "Ruby verify_trace_file failed" unless vr.ok?
raise "Ruby replay_trace_file failed" unless rr.ok?
puts JSON.generate(
  replayed_events: rr.replayed_events,
  final_state_hash: rr.final_state_hash,
  causal_edges_checked: rr.causal_edges_checked
)
"""
        rb_rep_proc = run_ruby(ruby_replay_script, str(trace_path))
        self.assertEqual(
            rb_rep_proc.returncode,
            0,
            f"Ruby replay failed:\nstdout={rb_rep_proc.stdout}\nstderr={rb_rep_proc.stderr}",
        )
        rb_replay = json.loads(rb_rep_proc.stdout.strip())
        self.assertEqual(py_replay.replayed_events, rb_replay["replayed_events"])
        self.assertEqual(py_replay.final_state_hash, rb_replay["final_state_hash"])
        self.assertEqual(py_replay.causal_edges_checked, rb_replay["causal_edges_checked"])

    def test_concurrent_python_ruby_100_round_pingpong(self) -> None:
        rounds = 100
        # 8 events per round * 100 + 1 INIT = 801 events; ring=2048 retains full history for export
        arena, arena_path = self._create_arena(
            "pingpong_100",
            arena_bytes=16 * 1024 * 1024,
            ring_capacity=2048,
            seed=0xCAFEBABE1234,
        )
        trace_path = self._temp_path("pingpong_100_trace", ".pdtr")

        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.RUBY)

        ruby_worker = r"""
require "polydet"

arena_path = ARGV[0]
rounds = Integer(ARGV[1])

PolyDet::Arena.open(arena_path) do |arena|
  cursor = 0
  completed = 0
  deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 25.0

  while completed < rounds
    ev = arena.try_consume_next(2, cursor)
    if ev.nil?
      raise "Ruby pingpong worker timed out at round #{completed}" if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.0001
      next
    end
    cursor = ev.next_cursor
    next unless ev.op == PolyDet::Op::BUF_PUBLISH && ev.actor_id == 1

    py_view = arena.acquire(ev.slot_id, ev.generation)
    arena.verify_crc(ev.slot_id, ev.generation, ev.payload_crc32c)
    vals = py_view.read_float64_array

    out_vals = vals.map { |v| v + 10.0 }
    rb_buf = arena.alloc_float64(vals.length, actor_id: 2, runtime: PolyDet::Runtime::RUBY)
    rb_buf.write_float64_array(out_vals)
    rb_pub = rb_buf.publish(
      actor_id: 2,
      runtime: PolyDet::Runtime::RUBY,
      prev_causal_seq: ev.seq,
      tag: "pong-#{completed}"
    )

    py_view.release(actor_id: 2, runtime: PolyDet::Runtime::RUBY, prev_causal_seq: rb_pub.seq)
    completed += 1
  end

  puts "completed=#{completed}"
end
"""
        proc = spawn_ruby(ruby_worker, str(arena_path), str(rounds))
        self._child_procs.append(proc)

        py_cursor = 0
        prev_causal_seq = 0
        elem_count = 64

        for r in range(rounds):
            py_buf = arena.alloc_array(1, (elem_count,), np.float64, runtime=Runtime.PYTHON)
            arr = py_buf.as_numpy()
            base = np.arange(elem_count, dtype=np.float64) + float(r * 100)
            arr[:] = base
            pub_seq, _ = py_buf.publish(
                actor_id=1,
                tag=f"ping-{r}",
                prev_causal_seq=prev_causal_seq,
                runtime=Runtime.PYTHON,
            )

            rb_ev = None
            deadline = time.monotonic() + 20.0
            while rb_ev is None:
                py_cursor, ev = arena.consume_next(1, py_cursor, runtime=Runtime.PYTHON)
                if ev is None:
                    if proc.poll() is not None and proc.returncode != 0:
                        stdout, stderr = proc.communicate(timeout=5)
                        self.fail(
                            f"Ruby worker exited early ({proc.returncode}) at round {r}: "
                            f"stdout={stdout} stderr={stderr}"
                        )
                    self.assertLess(
                        time.monotonic(),
                        deadline,
                        f"Timed out waiting for Ruby pong at round {r}",
                    )
                    time.sleep(0.0001)
                    continue
                if ev.op == Op.BUF_PUBLISH and ev.actor_id == 2:
                    rb_ev = ev

            rb_buf = arena.open_buffer(rb_ev.slot_id, rb_ev.generation, acquire=False)
            self.assertTrue(rb_buf.verify_crc(rb_ev.payload_crc32c))
            self.assertTrue(np.array_equal(rb_buf.as_numpy(), base + 10.0))

            c_seq, _ = arena.log_event(
                actor_id=1,
                op=Op.BUF_CONSUME,
                slot_id=rb_ev.slot_id,
                generation=rb_ev.generation,
                prev_causal_seq=rb_ev.seq,
                tag=f"ack-{r}",
                runtime=Runtime.PYTHON,
            )
            rel1 = arena.release(py_buf, actor_id=1, prev_causal_seq=c_seq)
            rel2 = arena.release(rb_buf, actor_id=1, prev_causal_seq=rel1)
            prev_causal_seq = rel2

        stdout, stderr = proc.communicate(timeout=20)
        self.assertEqual(proc.returncode, 0, f"Ruby failed: stdout={stdout} stderr={stderr}")
        self.assertIn(f"completed={rounds}", stdout)

        self.assertTrue(arena.verify_heap())
        st = arena.stats()
        self.assertEqual(st.active_slots, 0)
        self.assertEqual(st.data_used, 0)

        arena_rep = verify_arena(arena, raise_on_error=True)
        self.assertTrue(arena_rep.ok)

        arena.export_trace(str(trace_path))
        py_replay = replay_trace_file(str(trace_path), raise_on_error=True)
        self.assertTrue(py_replay.ok)
        self.assertEqual(py_replay.replayed_events, st.total_events)
        self.assertEqual(py_replay.final_state_hash, st.state_hash)
        self.assertGreaterEqual(py_replay.causal_edges_checked, 500)

        rb_verify_proc = run_ruby(
            r"""
require "json"
require "polydet"
rr = PolyDet.replay_trace_file(ARGV[0])
raise "replay failed" unless rr.ok?
puts JSON.generate(replayed_events: rr.replayed_events, final_state_hash: rr.final_state_hash)
""",
            str(trace_path),
        )
        self.assertEqual(rb_verify_proc.returncode, 0, rb_verify_proc.stderr)
        rb_replay = json.loads(rb_verify_proc.stdout.strip())
        self.assertEqual(rb_replay["replayed_events"], py_replay.replayed_events)
        self.assertEqual(rb_replay["final_state_hash"], py_replay.final_state_hash)

    def test_cross_runtime_adversarial_fault_detection(self) -> None:
        arena, arena_path = self._create_arena(
            "adversarial",
            arena_bytes=8 * 1024 * 1024,
            ring_capacity=512,
            seed=0xBADF00D,
        )
        good_trace = self._temp_path("adv_good", ".pdtr")
        bad_lamport_trace = self._temp_path("adv_bad_lamport", ".pdtr")
        bad_causal_trace = self._temp_path("adv_bad_causal", ".pdtr")
        bad_hash_trace = self._temp_path("adv_bad_hash", ".pdtr")
        bad_reserved_trace = self._temp_path("adv_bad_reserved", ".pdtr")

        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.RUBY)

        # (a) Python mutates NumPy buffer after publish -> Ruby verify_crc raises PolyDet::CorruptDataError
        buf_crc = arena.alloc_array(1, (16, 16), np.float64, runtime=Runtime.PYTHON)
        arr_crc = buf_crc.as_numpy()
        arr_crc[:] = 42.0
        pub_seq_crc, _ = buf_crc.publish(actor_id=1, tag="crc-tamper")
        arr_crc[3, 7] = 999.0  # Silent post-publish mutation

        ruby_crc_check = r"""
require "polydet"

PolyDet::Arena.open(ARGV[0]) do |arena|
  target_seq = Integer(ARGV[1])
  ev = nil
  while (c = arena.try_consume_next(2))
    if c.seq == target_seq
      ev = c
      break
    end
  end
  raise "missing event" if ev.nil?

  raised = false
  begin
    arena.verify_crc(ev.slot_id, ev.generation, ev.payload_crc32c)
  rescue PolyDet::CorruptDataError => e
    raised = true
    puts "caught_corrupt=#{e.status}"
  end
  raise "expected PolyDet::CorruptDataError" unless raised
end
"""
        crc_proc = run_ruby(ruby_crc_check, str(arena_path), str(pub_seq_crc))
        self.assertEqual(crc_proc.returncode, 0, f"stderr={crc_proc.stderr}\nstdout={crc_proc.stdout}")
        self.assertIn("caught_corrupt=-7", crc_proc.stdout)

        # Restore original value or release and create clean events for valid trace export
        stale_slot_id = buf_crc.slot_id
        stale_gen = buf_crc.generation
        stale_bytes = buf_crc.size

        # (b) Python releases buffer to refcount 0 -> Ruby acquire & read_float64_array raise StaleGenerationError
        rel_seq = arena.release(buf_crc, actor_id=1, prev_causal_seq=pub_seq_crc)

        # Also test ABA reuse of the exact same slot (slot_id=0 now has generation=2)
        aba_buf = arena.alloc_array(1, (8,), np.float64, runtime=Runtime.PYTHON)
        aba_buf.as_numpy()[:] = 7.0
        aba_pub_seq, _ = aba_buf.publish(actor_id=1, prev_causal_seq=rel_seq, tag="aba-reuse")

        ruby_stale_check = r"""
require "polydet"

PolyDet::Arena.open(ARGV[0]) do |arena|
  stale_slot = Integer(ARGV[1])
  stale_gen = Integer(ARGV[2])
  byte_size = Integer(ARGV[3])

  acquire_raised = false
  begin
    arena.acquire(stale_slot, stale_gen)
  rescue PolyDet::StaleGenerationError => e
    acquire_raised = true
    puts "acquire_stale=#{e.status}"
  end
  raise "expected StaleGenerationError on acquire" unless acquire_raised

  stale_handle = PolyDet::Buffer.new(
    arena: arena,
    slot_id: stale_slot,
    generation: stale_gen,
    size: byte_size,
    dtype: PolyDet::DType::FLOAT64
  )
  read_raised = false
  begin
    stale_handle.read_float64_array
  rescue PolyDet::StaleGenerationError => e
    read_raised = true
    puts "read_stale=#{e.status}"
  end
  raise "expected StaleGenerationError on read_float64_array" unless read_raised
end
"""
        stale_proc = run_ruby(
            ruby_stale_check,
            str(arena_path),
            str(stale_slot_id),
            str(stale_gen),
            str(stale_bytes),
        )
        self.assertEqual(
            stale_proc.returncode,
            0,
            f"stderr={stale_proc.stderr}\nstdout={stale_proc.stdout}",
        )
        self.assertIn("acquire_stale=-9", stale_proc.stdout)
        self.assertIn("read_stale=-9", stale_proc.stdout)

        arena.release(aba_buf, actor_id=1, prev_causal_seq=aba_pub_seq)
        arena.export_trace(str(good_trace))
        self.assertTrue(verify_trace_file(str(good_trace), raise_on_error=True).ok)

        # (c) Tampered .pdtr files fail in BOTH Python and Ruby verifiers
        raw_good = good_trace.read_bytes()
        self.assertEqual(EVENT_STRUCT_BYTES, 128)
        ev2_off = TRACE_HEADER_BYTES + 2 * EVENT_STRUCT_BYTES  # PD_OP_BUF_PUBLISH

        # 1. Tamper lamport_ts -> CausalOrderError / PolyDet::CausalError
        tampered = bytearray(raw_good)
        tampered[ev2_off + EVENT_OFFSET_LAMPORT_TS] ^= 0x02
        bad_lamport_trace.write_bytes(tampered)

        # 2. Tamper prev_causal_seq -> CausalOrderError / PolyDet::CausalError
        tampered = bytearray(raw_good)
        tampered[ev2_off + EVENT_OFFSET_PREV_CAUSAL_SEQ] ^= 0x08
        bad_causal_trace.write_bytes(tampered)

        # 3. Tamper state_hash -> CorruptDataError / PolyDet::CorruptDataError
        tampered = bytearray(raw_good)
        tampered[ev2_off + EVENT_OFFSET_STATE_HASH] ^= 0x01
        bad_hash_trace.write_bytes(tampered)

        # 4. Tamper ev.reserved (offset 112..128) -> CorruptDataError / PolyDet::CorruptDataError
        tampered = bytearray(raw_good)
        tampered[ev2_off + EVENT_OFFSET_RESERVED] ^= 0x01
        tampered[ev2_off + EVENT_OFFSET_RESERVED + 15] ^= 0x80
        bad_reserved_trace.write_bytes(tampered)

        with self.assertRaises(CausalOrderError):
            verify_trace_file(str(bad_lamport_trace), raise_on_error=True)
        with self.assertRaises(CausalOrderError):
            replay_trace_file(str(bad_lamport_trace), raise_on_error=True)

        with self.assertRaises(CausalOrderError):
            verify_trace_file(str(bad_causal_trace), raise_on_error=True)
        with self.assertRaises(CausalOrderError):
            replay_trace_file(str(bad_causal_trace), raise_on_error=True)

        with self.assertRaises(CorruptDataError):
            verify_trace_file(str(bad_hash_trace), raise_on_error=True)
        with self.assertRaises(CorruptDataError):
            replay_trace_file(str(bad_hash_trace), raise_on_error=True)

        with self.assertRaises(CorruptDataError):
            verify_trace_file(str(bad_reserved_trace), raise_on_error=True)
        with self.assertRaises(CorruptDataError):
            replay_trace_file(str(bad_reserved_trace), raise_on_error=True)

        ruby_tamper_check = r"""
require "polydet"

def expect_error(path, expected_klass, label)
  begin
    PolyDet.verify_trace_file(path, raise_on_error: true)
    raise "#{label}: verify_trace_file unexpectedly succeeded"
  rescue expected_klass
  end
  begin
    PolyDet.replay_trace_file(path, raise_on_error: true)
    raise "#{label}: replay_trace_file unexpectedly succeeded"
  rescue expected_klass => e
    puts "#{label}=#{e.class}:#{e.status}"
  end
end

expect_error(ARGV[0], PolyDet::CausalError, "lamport")
expect_error(ARGV[1], PolyDet::CausalError, "prev_causal_seq")
expect_error(ARGV[2], PolyDet::CorruptDataError, "state_hash")
expect_error(ARGV[3], PolyDet::CorruptDataError, "reserved")
"""
        rb_tamper_proc = run_ruby(
            ruby_tamper_check,
            str(bad_lamport_trace),
            str(bad_causal_trace),
            str(bad_hash_trace),
            str(bad_reserved_trace),
        )
        self.assertEqual(
            rb_tamper_proc.returncode,
            0,
            f"stderr={rb_tamper_proc.stderr}\nstdout={rb_tamper_proc.stdout}",
        )
        self.assertIn("lamport=PolyDet::CausalError:-8", rb_tamper_proc.stdout)
        self.assertIn("prev_causal_seq=PolyDet::CausalError:-8", rb_tamper_proc.stdout)
        self.assertIn("state_hash=PolyDet::CorruptDataError:-7", rb_tamper_proc.stdout)
        self.assertIn("reserved=PolyDet::CorruptDataError:-7", rb_tamper_proc.stdout)

        # (d) Forging Op.BUF_RELEASE via log_event is rejected in both Python and Ruby
        forge_buf = arena.alloc_bytes(1, 64, runtime=Runtime.PYTHON)
        with self.assertRaises(InvalidArgumentError):
            arena.log_event(
                actor_id=1,
                op=Op.BUF_RELEASE,
                slot_id=forge_buf.slot_id,
                generation=forge_buf.generation,
                runtime=Runtime.PYTHON,
            )

        ruby_forge_check = r"""
require "polydet"

PolyDet::Arena.open(ARGV[0]) do |arena|
  slot_id = Integer(ARGV[1])
  generation = Integer(ARGV[2])
  raised = false
  begin
    arena.log_event(
      actor_id: 2,
      runtime: PolyDet::Runtime::RUBY,
      op: PolyDet::Op::BUF_RELEASE,
      slot_id: slot_id,
      generation: generation
    )
  rescue PolyDet::InvalidError => e
    raised = true
    puts "forged_release=#{e.class}:#{e.status}"
  end
  raise "expected PolyDet::InvalidError for forged BUF_RELEASE" unless raised
end
"""
        rb_forge_proc = run_ruby(
            ruby_forge_check,
            str(arena_path),
            str(forge_buf.slot_id),
            str(forge_buf.generation),
        )
        self.assertEqual(
            rb_forge_proc.returncode,
            0,
            f"stderr={rb_forge_proc.stderr}\nstdout={rb_forge_proc.stdout}",
        )
        self.assertIn("forged_release=PolyDet::InvalidError:-1", rb_forge_proc.stdout)
        arena.release(forge_buf, actor_id=1)
        self.assertTrue(arena.verify_heap())

    def test_cross_process_memory_footprint(self) -> None:
        arena, arena_path = self._create_arena(
            "footprint_probe",
            arena_bytes=16 * 1024 * 1024,
            ring_capacity=512,
            seed=0x13572468,
        )
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.RUBY)

        buf = arena.alloc_array(1, (1024, 1024), np.float64, runtime=Runtime.PYTHON)
        buf.as_numpy()[:] = 3.14159265
        pub_seq, _ = buf.publish(actor_id=1, tag="footprint-8mb-tensor")

        ruby_hold = r"""
require "polydet"
PolyDet::Arena.open(ARGV[0]) do |arena|
  slot_id = Integer(ARGV[1])
  generation = Integer(ARGV[2])
  view = arena.acquire(slot_id, generation)
  ptr = view.pointer
  _head = ptr[0, 8].unpack1("E")
  _tail = ptr[view.size - 8, 8].unpack1("E")
  puts "READY"
  $stdout.flush
  $stdin.gets
  view.release(actor_id: 2, runtime: PolyDet::Runtime::RUBY)
end
"""
        env = os.environ.copy()
        env.setdefault("POLYDET_LIB", str(REPO_ROOT / "build" / "libpolydet.so"))
        proc = subprocess.Popen(
            [
                "ruby",
                "-Iruby/lib",
                "-e",
                ruby_hold,
                str(arena_path),
                str(buf.slot_id),
                str(buf.generation),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._child_procs.append(proc)

        ready_line = proc.stdout.readline().strip() if proc.stdout else ""
        self.assertEqual(ready_line, "READY")

        shm_bytes = dir_size_bytes(self._work_dir)
        rss_bytes = process_tree_rss_bytes(os.getpid())
        combined_bytes = shm_bytes + rss_bytes
        print(
            f"[footprint] shm={shm_bytes / (1024**2):.2f} MiB, "
            f"rss={rss_bytes / (1024**2):.2f} MiB, "
            f"combined={combined_bytes / (1024**2):.2f} MiB (< 128 MiB)",
            flush=True,
        )

        if proc.stdin:
            proc.stdin.write("DONE\n")
            proc.stdin.flush()
        stdout, stderr = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 0, stderr)

        arena.release(buf, actor_id=1, prev_causal_seq=pub_seq)
        self.assertEqual(arena.stats().active_slots, 0)
        self.assertTrue(arena.verify_heap())

        self.assertGreaterEqual(shm_bytes, 16 * 1024 * 1024)
        self.assertLess(
            combined_bytes,
            MAX_FOOTPRINT_BYTES,
            f"Exceeded 128 MiB combined footprint: shm={shm_bytes / (1024**2):.2f} MiB + "
            f"rss={rss_bytes / (1024**2):.2f} MiB = {combined_bytes / (1024**2):.2f} MiB",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

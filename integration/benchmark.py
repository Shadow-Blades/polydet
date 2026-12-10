#!/usr/bin/env python3
"""Zero-copy throughput/latency and Python <-> Ruby handoff benchmark for PolyDet."""

from __future__ import annotations

import os
import statistics
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

from polydet import Arena, DType, Op, Runtime

REPO_ROOT = Path(__file__).resolve().parents[1]
SANDBOX_DIR = Path("/dev/shm/polydet_1gb_test_sandbox")
PROTECTED_SANDBOX_FILES = frozenset(
    {
        "hostage_arena.bin",
        "active_reservation.lock",
        "README_RESERVED_BY_AI.txt",
    }
)

# Arena size stays <= 32 MiB to respect the <= 1024 MiB combined sandbox budget
BENCH_ARENA_BYTES = 24 * 1024 * 1024


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a pre-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def format_stats_row(
    label: str,
    payload_bytes: int,
    latencies_ns: list[int],
) -> str:
    sorted_us = sorted(ns / 1_000.0 for ns in latencies_ns)
    mean_us = statistics.fmean(sorted_us)
    p50_us = percentile(sorted_us, 50.0)
    p95_us = percentile(sorted_us, 95.0)
    p99_us = percentile(sorted_us, 99.0)
    total_s = sum(latencies_ns) / 1_000_000_000.0
    ops_per_s = len(latencies_ns) / total_s if total_s > 0 else 0.0
    mib_per_s = (len(latencies_ns) * payload_bytes / (1024.0 * 1024.0)) / total_s if total_s > 0 else 0.0
    return (
        f"{label:<16} | {len(latencies_ns):>5} | "
        f"{mean_us:>10.2f} | {p50_us:>10.2f} | {p95_us:>10.2f} | {p99_us:>10.2f} | "
        f"{ops_per_s:>9.1f} | {mib_per_s:>10.2f}"
    )


def benchmark_single_runtime_pipeline(
    arena: Arena,
    size_bytes: int,
    warmup: int,
    iters: int,
) -> list[int]:
    """Measure alloc -> write -> publish -> consume -> verify_crc -> release."""
    cursor = arena.event_count()
    latencies_ns: list[int] = []

    for i in range(warmup + iters):
        t0 = time.perf_counter_ns()

        buf = arena.alloc_bytes(1, size_bytes, dtype=DType.UINT8, runtime=Runtime.PYTHON)
        arr = buf.as_numpy()
        arr.fill((i + 0x5A) & 0xFF)
        pub_seq, _ = buf.publish(actor_id=1, tag="bench", runtime=Runtime.PYTHON)

        pub_ev = None
        while True:
            cursor, ev = arena.consume_next(2, cursor, runtime=Runtime.PYTHON)
            if ev is None:
                break
            if ev.seq == pub_seq:
                pub_ev = ev
                break
        if pub_ev is None:
            raise RuntimeError(f"Failed to consume published event seq={pub_seq}")

        arena.verify_crc(pub_ev.slot_id, pub_ev.generation, pub_ev.payload_crc32c)
        rel_seq = buf.release(actor_id=1, prev_causal_seq=pub_ev.seq, runtime=Runtime.PYTHON)
        cursor = max(cursor, rel_seq)

        t1 = time.perf_counter_ns()
        if i >= warmup:
            latencies_ns.append(t1 - t0)

    if not arena.verify_heap() or arena.stats().active_slots != 0:
        raise RuntimeError("Arena leaked slots or corrupted heap during benchmark")
    return latencies_ns


def process_tree_rss_mib(root_pid: int) -> float:
    children_map: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="utf-8")
            rparen = raw.rfind(")")
            if rparen < 0:
                continue
            ppid = int(raw[rparen + 2 :].split()[1])
            children_map.setdefault(ppid, []).append(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue

    total_kb = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    total_kb += int(line.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            pass
        stack.extend(children_map.get(pid, ()))
    return total_kb / 1024.0


def benchmark_python_ruby_1mb_handoff(
    arena_path: Path,
    warmup: int = 3,
    iters: int = 20,
) -> tuple[list[int], float, float]:
    """Measure cross-process Python -> Ruby handoff latency on a 1 MiB float64 tensor."""
    tensor_bytes = 1024 * 1024
    elem_count = tensor_bytes // 8  # 131,072 float64 elements
    total_rounds = warmup + iters

    arena = Arena.create(
        str(arena_path),
        BENCH_ARENA_BYTES,
        ring_capacity=1024,
        seed=0xBEEF2026,
    )
    proc: subprocess.Popen[str] | None = None
    try:
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.RUBY)

        ruby_worker = r"""
require "polydet"

arena_path = ARGV[0]
total_rounds = Integer(ARGV[1])

PolyDet::Arena.open(arena_path) do |arena|
  cursor = 0
  completed = 0
  puts "READY"
  $stdout.flush

  while completed < total_rounds
    ev = arena.try_consume_next(2, cursor)
    if ev.nil?
      sleep 0.00005
      next
    end
    cursor = ev.next_cursor
    next unless ev.op == PolyDet::Op::BUF_PUBLISH && ev.actor_id == 1

    buf = arena.acquire(ev.slot_id, ev.generation)
    arena.verify_crc(ev.slot_id, ev.generation, ev.payload_crc32c)
    vals = buf.read_float64_array
    raise "unexpected len #{vals.length}" unless vals.length == 131072

    ack = arena.log_event(
      actor_id: 2,
      runtime: PolyDet::Runtime::RUBY,
      op: PolyDet::Op::BUF_CONSUME,
      slot_id: ev.slot_id,
      generation: ev.generation,
      prev_causal_seq: ev.seq,
      tag: "rb-handoff-ack"
    )
    buf.release(actor_id: 2, runtime: PolyDet::Runtime::RUBY, prev_causal_seq: ack.seq)
    completed += 1
  end
end
"""
        env = os.environ.copy()
        env.setdefault("POLYDET_LIB", str(REPO_ROOT / "build" / "libpolydet.so"))
        proc = subprocess.Popen(
            ["ruby", "-Iruby/lib", "-e", ruby_worker, str(arena_path), str(total_rounds)],
            cwd=str(REPO_ROOT),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        ready = proc.stdout.readline().strip() if proc.stdout else ""
        if ready != "READY":
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Ruby benchmark worker failed to start: ready={ready!r}, stderr={stderr}")

        latencies_ns: list[int] = []
        py_cursor = arena.event_count()
        prev_seq = 0
        sample = np.linspace(0.0, 100.0, elem_count, dtype=np.float64)

        for r in range(total_rounds):
            t0 = time.perf_counter_ns()

            buf = arena.alloc_array(1, (elem_count,), np.float64, runtime=Runtime.PYTHON)
            buf.as_numpy()[:] = sample
            pub_seq, _ = buf.publish(
                actor_id=1,
                tag="handoff-1mb",
                prev_causal_seq=prev_seq,
                runtime=Runtime.PYTHON,
            )

            ack_ev = None
            deadline = time.monotonic() + 20.0
            while ack_ev is None:
                py_cursor, ev = arena.consume_next(1, py_cursor, runtime=Runtime.PYTHON)
                if ev is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Timed out waiting for Ruby ack at round {r}")
                    time.sleep(0.00005)
                    continue
                if ev.op == Op.BUF_CONSUME and ev.actor_id == 2 and ev.prev_causal_seq == pub_seq:
                    ack_ev = ev

            t1 = time.perf_counter_ns()
            rel_seq = buf.release(actor_id=1, prev_causal_seq=ack_ev.seq, runtime=Runtime.PYTHON)
            prev_seq = rel_seq

            if r >= warmup:
                latencies_ns.append(t1 - t0)

        peak_shm_mib = sandbox_shm_mib()
        peak_rss_mib = process_tree_rss_mib(os.getpid())

        stdout, stderr = proc.communicate(timeout=15)
        if proc.returncode != 0:
            raise RuntimeError(f"Ruby worker failed ({proc.returncode}): {stdout}\n{stderr}")

        if not arena.verify_heap() or arena.stats().active_slots != 0:
            raise RuntimeError("Arena leaked slots in Python -> Ruby handoff benchmark")

        return latencies_ns, peak_shm_mib, peak_rss_mib
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        arena.close()
        if arena_path.name not in PROTECTED_SANDBOX_FILES:
            try:
                Arena.unlink(str(arena_path))
            except Exception:
                arena_path.unlink(missing_ok=True)


def sandbox_shm_mib() -> float:
    if not SANDBOX_DIR.exists():
        return 0.0
    total = sum(p.stat().st_size for p in SANDBOX_DIR.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def main() -> int:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    bench_arena_path = SANDBOX_DIR / f"polydet_bench_{os.getpid()}_{uuid.uuid4().hex[:8]}.pd"
    handoff_arena_path = SANDBOX_DIR / f"polydet_handoff_{os.getpid()}_{uuid.uuid4().hex[:8]}.pd"

    configs = [
        ("4 KiB", 4 * 1024, 20, 400),
        ("64 KiB", 64 * 1024, 10, 200),
        ("1 MiB", 1024 * 1024, 5, 60),
        ("16 MiB", 16 * 1024 * 1024, 2, 12),
    ]

    print("PolyDet Zero-Copy Benchmark (Arena in /dev/shm/polydet_1gb_test_sandbox)")
    print(f"Sandbox shm before run: {sandbox_shm_mib():.2f} MiB")
    print("-" * 104)
    print(
        f"{'Workload':<16} | {'Iters':>5} | {'Mean (us)':>10} | {'P50 (us)':>10} | "
        f"{'P95 (us)':>10} | {'P99 (us)':>10} | {'Ops/s':>9} | {'MiB/s':>10}"
    )
    print("-" * 104)

    arena = Arena.create(
        str(bench_arena_path),
        BENCH_ARENA_BYTES,
        ring_capacity=1024,
        seed=0x20261210,
    )
    try:
        arena.register_actor(1, Runtime.PYTHON)
        arena.register_actor(2, Runtime.PYTHON)

        for label, size_bytes, warmup, iters in configs:
            lats = benchmark_single_runtime_pipeline(arena, size_bytes, warmup, iters)
            print(format_stats_row(label, size_bytes, lats))
    finally:
        arena.close()
        if bench_arena_path.name not in PROTECTED_SANDBOX_FILES:
            try:
                Arena.unlink(str(bench_arena_path))
            except Exception:
                bench_arena_path.unlink(missing_ok=True)

    handoff_lats, peak_shm_mib, peak_rss_mib = benchmark_python_ruby_1mb_handoff(
        handoff_arena_path, warmup=3, iters=20
    )
    print("-" * 104)
    print(format_stats_row("Py->Rb 1MiB f64", 1024 * 1024, handoff_lats))
    print("-" * 104)
    print(
        f"Peak Py+Rb combined budget: shm={peak_shm_mib:.2f} MiB + "
        f"rss={peak_rss_mib:.2f} MiB = {peak_shm_mib + peak_rss_mib:.2f} MiB (limit <= 1024.00 MiB)"
    )
    print(f"Sandbox shm after cleanup: {sandbox_shm_mib():.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

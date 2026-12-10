#!/usr/bin/env python3
"""Honest, apples-to-apples cross-process IPC benchmark comparing PolyDet vs standard baselines."""

from __future__ import annotations

import argparse
import gc
import http.client
import json
import math
import multiprocessing
import os
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import tracemalloc
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_PKG_DIR = REPO_ROOT / "python"
if str(PYTHON_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_PKG_DIR))

METHOD_JSON = "UnixSock + JSON"
METHOD_HTTP = "Localhost HTTP"
METHOD_PIPE = "MP Pipe (pickle)"
METHOD_RAW = "UnixSock + Raw"
METHOD_PD_FULL = "PolyDet (Full+CRC)"
METHOD_PD_PREALLOC = "PolyDet (Prealloc)"
METHOD_PD_FASTRING = "PolyDet (FastRing)"

METHODS_ORDER = (
    METHOD_JSON,
    METHOD_HTTP,
    METHOD_PIPE,
    METHOD_RAW,
    METHOD_PD_FULL,
    METHOD_PD_PREALLOC,
    METHOD_PD_FASTRING,
)

# (label, payload_bytes, per-method (warmup, iters))
# Iteration counts scale with payload size so total suite runtime stays ~5-15 seconds.
WORKLOADS: list[tuple[str, int, dict[str, tuple[int, int]]]] = [
    (
        "4 KiB",
        4 * 1024,
        {
            METHOD_JSON: (3, 60),
            METHOD_HTTP: (10, 100),
            METHOD_PIPE: (10, 150),
            METHOD_RAW: (10, 150),
            METHOD_PD_FULL: (10, 100),
            METHOD_PD_PREALLOC: (10, 150),
            METHOD_PD_FASTRING: (20, 300),
        },
    ),
    (
        "64 KiB",
        64 * 1024,
        {
            METHOD_JSON: (2, 20),
            METHOD_HTTP: (5, 80),
            METHOD_PIPE: (5, 100),
            METHOD_RAW: (5, 100),
            METHOD_PD_FULL: (5, 80),
            METHOD_PD_PREALLOC: (5, 120),
            METHOD_PD_FASTRING: (10, 200),
        },
    ),
    (
        "1 MiB",
        1024 * 1024,
        {
            METHOD_JSON: (1, 5),
            METHOD_HTTP: (3, 30),
            METHOD_PIPE: (3, 30),
            METHOD_RAW: (3, 40),
            METHOD_PD_FULL: (3, 40),
            METHOD_PD_PREALLOC: (3, 50),
            METHOD_PD_FASTRING: (5, 60),
        },
    ),
    (
        "16 MiB",
        16 * 1024 * 1024,
        {
            METHOD_JSON: (1, 2),
            METHOD_HTTP: (1, 6),
            METHOD_PIPE: (2, 6),
            METHOD_RAW: (2, 10),
            METHOD_PD_FULL: (2, 10),
            METHOD_PD_PREALLOC: (2, 15),
            METHOD_PD_FASTRING: (3, 15),
        },
    ),
]


@dataclass(frozen=True)
class CaseResult:
    """Measured metrics for a single (payload_size, method) cross-process run."""

    size_label: str
    payload_bytes: int
    method: str
    iters: int
    p50_us: float
    p95_us: float
    mean_us: float
    mib_per_s: float
    peak_rss_mib: float
    gc_colls: int
    pyalloc_peak_kib: float


def create_temp_dir(prefix: str = "polydet_vs_bench_") -> tempfile.TemporaryDirectory[str]:
    """Create a TemporaryDirectory in /dev/shm when writable, else default tempdir."""
    shm = Path("/dev/shm")
    base = str(shm) if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK) else None
    return tempfile.TemporaryDirectory(prefix=prefix, dir=base)


def dir_size_mib(directory: Path) -> float:
    """Return total byte size in MiB of regular files under directory."""
    if not directory.exists():
        return 0.0
    total = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def read_proc_vmhwm_kb(pid: int) -> int:
    """Read kernel-tracked peak RSS (VmHWM in KiB) from /proc/<pid>/status."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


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


def round_expected(base_sum: float, round_idx: int) -> tuple[float, float, float, float]:
    """Compute deterministic first, last, sum, and tolerance for round_idx."""
    delta = float(round_idx + 1)
    exp_first = delta
    exp_last = 100.0 + delta
    exp_sum = base_sum + 2.0 * delta
    tol = 1e-6 * max(1.0, abs(exp_sum))
    return exp_first, exp_last, exp_sum, tol


def verify_payload_array(
    arr: np.ndarray,
    n_elems: int,
    base_sum: float,
    round_idx: int,
) -> None:
    """Validate float64 ndarray shape, endpoints, and full-array sum."""
    if arr.ndim != 1 or arr.shape[0] != n_elems or arr.dtype != np.float64:
        raise ValueError(
            f"Array metadata mismatch: shape={arr.shape}, dtype={arr.dtype}, expected=({n_elems}, float64)"
        )
    exp_first, exp_last, exp_sum, tol = round_expected(base_sum, round_idx)
    first = float(arr[0])
    last = float(arr[-1])
    if first != exp_first or last != exp_last:
        raise ValueError(
            f"Round {round_idx} endpoint mismatch: got ({first}, {last}), expected ({exp_first}, {exp_last})"
        )
    total = float(arr.sum())
    if not math.isfinite(total) or abs(total - exp_sum) > tol:
        raise ValueError(f"Round {round_idx} sum mismatch: got {total}, expected {exp_sum} +/- {tol}")


def verify_payload_list(
    vals: list[float],
    n_elems: int,
    base_sum: float,
    round_idx: int,
) -> None:
    """Validate JSON-decoded float list length, endpoints, and full sum."""
    if not isinstance(vals, list) or len(vals) != n_elems:
        raise ValueError(f"JSON list length mismatch: got {type(vals)} len={len(vals) if isinstance(vals, list) else -1}")
    exp_first, exp_last, exp_sum, tol = round_expected(base_sum, round_idx)
    first = float(vals[0])
    last = float(vals[-1])
    if first != exp_first or last != exp_last:
        raise ValueError(
            f"Round {round_idx} JSON endpoint mismatch: got ({first}, {last}), expected ({exp_first}, {exp_last})"
        )
    total = float(sum(vals))
    if not math.isfinite(total) or abs(total - exp_sum) > tol:
        raise ValueError(f"Round {round_idx} JSON sum mismatch: got {total}, expected {exp_sum} +/- {tol}")


def recv_exact_into(sock: socket.socket, mv: memoryview) -> None:
    """Fill memoryview mv completely from stream socket sock."""
    total = len(mv)
    received = 0
    while received < total:
        n = sock.recv_into(mv[received:])
        if n == 0:
            raise EOFError(f"Unexpected EOF after {received}/{total} bytes")
        received += n


def recv_u64(sock: socket.socket, buf: bytearray) -> int:
    """Receive an 8-byte little-endian uint64 from sock."""
    recv_exact_into(sock, memoryview(buf))
    return struct.unpack("<Q", buf)[0]


def send_u64(sock: socket.socket, value: int) -> None:
    """Send an 8-byte little-endian uint64 on sock."""
    sock.sendall(struct.pack("<Q", value))


def gc_collections_total(stats: list[dict[str, int]]) -> int:
    """Sum GC collection counts across all generations."""
    return sum(int(entry.get("collections", 0)) for entry in stats)


def sync_read_byte(fd: int) -> None:
    """Read exactly one synchronization byte from pipe fd."""
    data = os.read(fd, 1)
    if data != b"\x01":
        raise EOFError(f"Sync pipe closed unexpectedly (got {data!r})")


def sync_write_byte(fd: int) -> None:
    """Write one synchronization byte to pipe fd."""
    os.write(fd, b"\x01")


def arena_bytes_for_payload(payload_bytes: int) -> int:
    """Choose arena size appropriate for payload_bytes with ~2 MiB metadata headroom."""
    return max(2 * 1024 * 1024, payload_bytes + 4 * 1024 * 1024)


def poll_polydet_event(
    arena: Any,
    actor_id: int,
    cursor: int,
    predicate: Callable[[Any], bool],
    timeout_s: float = 30.0,
) -> tuple[int, Any]:
    """Poll PolyDet ring until an event matching predicate arrives."""
    spins = 0
    deadline: float | None = None
    while True:
        cursor, ev = arena.consume_next(actor_id, cursor, runtime=2)  # Runtime.PYTHON == 2
        if ev is not None:
            if predicate(ev):
                return cursor, ev
            continue
        spins += 1
        if spins <= 64:
            os.sched_yield()
        elif spins <= 256:
            time.sleep(0.00001)
        else:
            if deadline is None:
                deadline = time.monotonic() + timeout_s
            elif time.monotonic() > deadline:
                raise TimeoutError(f"Timed out polling PolyDet ring for actor={actor_id}")
            time.sleep(0.00005)


def run_phased_worker(
    warmup: int,
    iters: int,
    p2w_r: int,
    w2p_w: int,
    status_w: int,
    step_fn: Callable[[int], None],
    cleanup_fn: Callable[[], None],
) -> None:
    """Execute worker warmup, synchronized measured rounds, RSS capture, and 1 tracemalloc probe."""
    try:
        for r in range(warmup):
            step_fn(r)

        sync_read_byte(p2w_r)
        gc.collect()
        gc_before = gc.get_stats()
        sync_write_byte(w2p_w)

        for r in range(warmup, warmup + iters):
            step_fn(r)

        sync_read_byte(p2w_r)
        gc_after = gc.get_stats()
        gc_colls = gc_collections_total(gc_after) - gc_collections_total(gc_before)
        hwm_kb = read_proc_vmhwm_kb(os.getpid())

        tracemalloc.start()
        sync_write_byte(w2p_w)
        step_fn(warmup + iters)
        _, pyalloc_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sync_read_byte(p2w_r)
        cleanup_fn()
        payload = json.dumps(
            {
                "hwm_kb": hwm_kb,
                "gc_colls": gc_colls,
                "pyalloc_peak": pyalloc_peak,
            }
        ).encode("utf-8")
        os.write(status_w, payload)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        os._exit(1)
    finally:
        for fd in (p2w_r, w2p_w, status_w):
            try:
                os.close(fd)
            except OSError:
                pass
    os._exit(0)


def run_phased_producer(
    worker_pid: int,
    warmup: int,
    iters: int,
    p2w_w: int,
    w2p_r: int,
    status_r: int,
    step_fn: Callable[[int, bool], None],
    cleanup_fn: Callable[[], None],
) -> dict[str, Any]:
    """Coordinate warmup, timed rounds, Peak RSS, GC stats, and tracemalloc probe with worker."""
    latencies_ns: list[int] = []
    worker_waited = False
    try:
        for r in range(warmup):
            step_fn(r, False)

        gc.collect()
        gc_before = gc.get_stats()
        sync_write_byte(p2w_w)
        sync_read_byte(w2p_r)

        for r in range(warmup, warmup + iters):
            t0 = time.perf_counter_ns()
            step_fn(r, True)
            t1 = time.perf_counter_ns()
            latencies_ns.append(t1 - t0)

        gc_after = gc.get_stats()
        prod_gc_colls = gc_collections_total(gc_after) - gc_collections_total(gc_before)
        prod_hwm_kb = read_proc_vmhwm_kb(os.getpid())

        tracemalloc.start()
        sync_write_byte(p2w_w)
        sync_read_byte(w2p_r)
        step_fn(warmup + iters, False)
        _, prod_pyalloc_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sync_write_byte(p2w_w)

        _, status = os.waitpid(worker_pid, 0)
        worker_waited = True
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
            raise RuntimeError(f"Worker process {worker_pid} failed with wait status {status}")

        raw_chunks: list[bytes] = []
        while True:
            chunk = os.read(status_r, 4096)
            if not chunk:
                break
            raw_chunks.append(chunk)
        worker_info = json.loads(b"".join(raw_chunks).decode("utf-8"))

        cleanup_fn()

        return {
            "latencies_ns": latencies_ns,
            "peak_rss_mib": (prod_hwm_kb + int(worker_info["hwm_kb"])) / 1024.0,
            "gc_colls": prod_gc_colls + int(worker_info["gc_colls"]),
            "pyalloc_peak_kib": (prod_pyalloc_peak + int(worker_info["pyalloc_peak"])) / 1024.0,
        }
    finally:
        if not worker_waited:
            try:
                os.kill(worker_pid, 9)
                os.waitpid(worker_pid, 0)
            except OSError:
                pass
        for fd in (p2w_w, w2p_r, status_r):
            try:
                os.close(fd)
            except OSError:
                pass


def spawn_with_pipes() -> tuple[int, tuple[int, int, int, int, int, int]]:
    """Create sync/status pipes and fork a child worker process."""
    p2w_r, p2w_w = os.pipe()
    w2p_r, w2p_w = os.pipe()
    status_r, status_w = os.pipe()
    pid = os.fork()
    return pid, (p2w_r, p2w_w, w2p_r, w2p_w, status_r, status_w)


def close_unused_parent_fds(fds: tuple[int, int, int, int, int, int]) -> tuple[int, int, int]:
    """Close worker-side pipe descriptors in producer and return (p2w_w, w2p_r, status_r)."""
    p2w_r, p2w_w, w2p_r, w2p_w, status_r, status_w = fds
    for fd in (p2w_r, w2p_w, status_w):
        os.close(fd)
    return p2w_w, w2p_r, status_r


def close_unused_worker_fds(fds: tuple[int, int, int, int, int, int]) -> tuple[int, int, int]:
    """Close producer-side pipe descriptors in worker and return (p2w_r, w2p_w, status_w)."""
    p2w_r, p2w_w, w2p_r, w2p_w, status_r, status_w = fds
    for fd in (p2w_w, w2p_r, status_r):
        os.close(fd)
    return p2w_r, w2p_w, status_w


def bench_unix_json(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Baseline 1: AF_UNIX socketpair + JSON serialization/deserialization."""
    p_sock, w_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pid, fds = spawn_with_pipes()

    if pid == 0:
        p_sock.close()
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)
        hdr_buf = bytearray(8)

        def step(r: int) -> None:
            msg_len = recv_u64(w_sock, hdr_buf)
            msg_buf = bytearray(msg_len)
            recv_exact_into(w_sock, memoryview(msg_buf))
            vals = json.loads(msg_buf)
            verify_payload_list(vals, n_elems, base_sum, r)
            send_u64(w_sock, r)

        run_phased_worker(warmup, iters, p2w_r, w2p_w, status_w, step, w_sock.close)

    w_sock.close()
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    src = base.copy()
    ack_buf = bytearray(8)

    def prod_step(r: int, _timed: bool) -> None:
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        src[0] = exp_first
        src[-1] = exp_last
        encoded = json.dumps(src.tolist()).encode("utf-8")
        p_sock.sendall(struct.pack("<Q", len(encoded)) + encoded)
        ack = recv_u64(p_sock, ack_buf)
        if ack != r:
            raise ValueError(f"Unexpected ACK {ack} != {r}")

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, p_sock.close)


def bench_unix_raw(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Baseline 2: AF_UNIX socketpair + raw memoryview sendall/recv_into."""
    p_sock, w_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pid, fds = spawn_with_pipes()

    if pid == 0:
        p_sock.close()
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)
        dst = np.empty(n_elems, dtype=np.float64)
        dst_mv = memoryview(dst).cast("B")

        def step(r: int) -> None:
            recv_exact_into(w_sock, dst_mv)
            verify_payload_array(dst, n_elems, base_sum, r)
            send_u64(w_sock, r)

        run_phased_worker(warmup, iters, p2w_r, w2p_w, status_w, step, w_sock.close)

    w_sock.close()
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    src = base.copy()
    src_mv = memoryview(src).cast("B")
    ack_buf = bytearray(8)

    def prod_step(r: int, _timed: bool) -> None:
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        src[0] = exp_first
        src[-1] = exp_last
        p_sock.sendall(src_mv)
        ack = recv_u64(p_sock, ack_buf)
        if ack != r:
            raise ValueError(f"Unexpected ACK {ack} != {r}")

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, p_sock.close)


def bench_mp_pipe(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Baseline 3: multiprocessing.Pipe (pickle) cross-process array transfer."""
    p_conn, w_conn = multiprocessing.Pipe(duplex=True)
    pid, fds = spawn_with_pipes()

    if pid == 0:
        p_conn.close()
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)

        def step(r: int) -> None:
            arr = w_conn.recv()
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"Expected ndarray, got {type(arr)}")
            verify_payload_array(arr, n_elems, base_sum, r)
            w_conn.send(r)

        run_phased_worker(warmup, iters, p2w_r, w2p_w, status_w, step, w_conn.close)

    w_conn.close()
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    src = base.copy()

    def prod_step(r: int, _timed: bool) -> None:
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        src[0] = exp_first
        src[-1] = exp_last
        p_conn.send(src)
        ack = p_conn.recv()
        if ack != r:
            raise ValueError(f"Unexpected Pipe ACK {ack} != {r}")

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, p_conn.close)


def bench_localhost_http(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Baseline 4: ThreadingHTTPServer + persistent HTTP/1.1 keep-alive connection."""
    port_r, port_w = os.pipe()
    pid, fds = spawn_with_pipes()

    if pid == 0:
        os.close(port_r)
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)

        class BenchHTTPServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        class BenchHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def setup(self) -> None:
                super().setup()
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b""
                round_idx = int(self.headers.get("X-Round", "-1"))
                arr = np.frombuffer(body, dtype=np.float64)
                verify_payload_array(arr, n_elems, base_sum, round_idx)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"OK")

        try:
            srv = BenchHTTPServer(("127.0.0.1", 0), BenchHandler)
            os.write(port_w, struct.pack("<I", srv.server_port))
            os.close(port_w)
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_thread.start()

            # HTTP requests are driven sequentially from producer; worker thread synchronizes at phase barriers.
            sync_read_byte(p2w_r)
            gc.collect()
            gc_before = gc.get_stats()
            sync_write_byte(w2p_w)

            sync_read_byte(p2w_r)
            gc_after = gc.get_stats()
            gc_colls = gc_collections_total(gc_after) - gc_collections_total(gc_before)
            hwm_kb = read_proc_vmhwm_kb(os.getpid())

            tracemalloc.start()
            sync_write_byte(w2p_w)
            sync_read_byte(p2w_r)
            _, pyalloc_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            srv.shutdown()
            srv.server_close()
            srv_thread.join(timeout=5.0)

            payload = json.dumps(
                {
                    "hwm_kb": hwm_kb,
                    "gc_colls": gc_colls,
                    "pyalloc_peak": pyalloc_peak,
                }
            ).encode("utf-8")
            os.write(status_w, payload)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            os._exit(1)
        finally:
            for fd in (p2w_r, w2p_w, status_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
        os._exit(0)

    os.close(port_w)
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    port = struct.unpack("<I", os.read(port_r, 4))[0]
    os.close(port_r)

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    conn.connect()
    if conn.sock is not None:
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    src = base.copy()
    src_mv = memoryview(src).cast("B")
    len_str = str(payload_bytes)

    def prod_step(r: int, _timed: bool) -> None:
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        src[0] = exp_first
        src[-1] = exp_last
        conn.request(
            "POST",
            "/payload",
            body=src_mv,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": len_str,
                "X-Round": str(r),
            },
        )
        resp = conn.getresponse()
        ack = resp.read()
        if resp.status != 200 or ack != b"OK":
            raise RuntimeError(f"HTTP round {r} failed: status={resp.status}, ack={ack!r}")

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, conn.close)


def bench_polydet_full(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
    work_dir: Path,
) -> dict[str, Any]:
    """PolyDet (Full+CRC): dynamic alloc_array + copy + publish(CRC32C) -> consume + verify_crc + sum + log_consume + release."""
    from polydet import Arena, Op, Runtime, verify_arena

    arena_path = work_dir / f"pd_full_{os.getpid()}.pd"
    ready_r, ready_w = os.pipe()
    pid, fds = spawn_with_pipes()

    if pid == 0:
        os.close(ready_w)
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)
        arena: Arena | None = None
        try:
            sync_read_byte(ready_r)
            os.close(ready_r)
            arena = Arena.open(str(arena_path))
            w_cursor = 0

            def step(r: int) -> None:
                nonlocal w_cursor
                w_cursor, ev = poll_polydet_event(
                    arena,
                    actor_id=2,
                    cursor=w_cursor,
                    predicate=lambda e: e.op == Op.BUF_PUBLISH and e.actor_id == 1,
                )
                wbuf = arena.open_buffer(ev.slot_id, ev.generation, acquire=True)
                arena.verify_crc(ev.slot_id, ev.generation, ev.payload_crc32c)
                rcv_arr = wbuf.as_numpy()
                verify_payload_array(rcv_arr, n_elems, base_sum, r)
                del rcv_arr
                ack_seq, _ = arena.log_event(
                    actor_id=2,
                    op=Op.BUF_CONSUME,
                    slot_id=ev.slot_id,
                    generation=ev.generation,
                    prev_causal_seq=ev.seq,
                    meta=(r, 0),
                    tag="ack",
                    runtime=Runtime.PYTHON,
                )
                wbuf.release(actor_id=2, prev_causal_seq=ack_seq, runtime=Runtime.PYTHON)

            run_phased_worker(
                warmup,
                iters,
                p2w_r,
                w2p_w,
                status_w,
                step,
                lambda: arena.close() if arena is not None else None,
            )
        except Exception:
            if arena is not None:
                arena.close()
            traceback.print_exc(file=sys.stderr)
            os._exit(1)

    os.close(ready_r)
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    arena = Arena.create(
        str(arena_path),
        arena_bytes_for_payload(payload_bytes),
        ring_capacity=2048,
        seed=0x20261210,
    )
    arena.register_actor(1, Runtime.PYTHON)
    arena.register_actor(2, Runtime.PYTHON)
    p_cursor = arena.event_count()
    prev_seq = 0
    sync_write_byte(ready_w)
    os.close(ready_w)

    src = base.copy()

    def prod_step(r: int, _timed: bool) -> None:
        nonlocal p_cursor, prev_seq
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        src[0] = exp_first
        src[-1] = exp_last

        buf = arena.alloc_array(1, (n_elems,), np.float64, runtime=Runtime.PYTHON)
        buf_arr = buf.as_numpy()
        buf_arr[:] = src
        del buf_arr
        pub_seq, _ = buf.publish(
            actor_id=1,
            tag="bench",
            prev_causal_seq=prev_seq,
            runtime=Runtime.PYTHON,
        )
        p_cursor = pub_seq

        p_cursor, rel_ev = poll_polydet_event(
            arena,
            actor_id=1,
            cursor=p_cursor,
            predicate=lambda e: (
                e.op == Op.BUF_RELEASE
                and e.actor_id == 2
                and e.slot_id == buf.slot_id
                and e.generation == buf.generation
            ),
        )
        prev_seq = buf.release(actor_id=1, prev_causal_seq=rel_ev.seq, runtime=Runtime.PYTHON)

    def cleanup() -> None:
        try:
            if not arena.verify_heap() or arena.stats().active_slots != 0:
                raise RuntimeError("PolyDet Full+CRC leaked slots or corrupted heap")
            verify_arena(arena, raise_on_error=True)
        finally:
            arena.close()
            try:
                Arena.unlink(str(arena_path))
            except Exception:
                arena_path.unlink(missing_ok=True)

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, cleanup)


def bench_polydet_prealloc(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
    work_dir: Path,
) -> dict[str, Any]:
    """PolyDet (Prealloc): pre-allocated shared-memory as_numpy() views + O(1) causal Op.CUSTOM handoff."""
    from polydet import Arena, Op, Runtime, verify_arena

    arena_path = work_dir / f"pd_pre_{os.getpid()}.pd"
    ready_r, ready_w = os.pipe()
    pid, fds = spawn_with_pipes()

    if pid == 0:
        os.close(ready_w)
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)
        arena: Arena | None = None
        rcv_arr: np.ndarray | None = None
        wbuf: Any = None
        last_ack_seq = 0
        try:
            sync_read_byte(ready_r)
            os.close(ready_r)
            arena = Arena.open(str(arena_path))
            w_cursor = 0
            w_cursor, init_ev = poll_polydet_event(
                arena,
                actor_id=2,
                cursor=w_cursor,
                predicate=lambda e: e.op == Op.BUF_PUBLISH and e.actor_id == 1,
            )
            wbuf = arena.open_buffer(init_ev.slot_id, init_ev.generation, acquire=True)
            rcv_arr = wbuf.as_numpy()
            last_ack_seq, _ = arena.log_event(
                actor_id=2,
                op=Op.BUF_CONSUME,
                slot_id=init_ev.slot_id,
                generation=init_ev.generation,
                prev_causal_seq=init_ev.seq,
                meta=(0, 0),
                tag="ready",
                runtime=Runtime.PYTHON,
            )

            def step(r: int) -> None:
                nonlocal w_cursor, last_ack_seq
                w_cursor, ev = poll_polydet_event(
                    arena,
                    actor_id=2,
                    cursor=w_cursor,
                    predicate=lambda e: e.op == Op.CUSTOM and e.actor_id == 1,
                )
                if ev.meta[0] != r:
                    raise ValueError(f"Expected round {r}, got event meta {ev.meta}")
                assert rcv_arr is not None
                verify_payload_array(rcv_arr, n_elems, base_sum, r)
                last_ack_seq, _ = arena.log_event(
                    actor_id=2,
                    op=Op.CUSTOM,
                    slot_id=wbuf.slot_id,
                    generation=wbuf.generation,
                    prev_causal_seq=ev.seq,
                    meta=(r, 1),
                    tag="ack",
                    runtime=Runtime.PYTHON,
                )
                w_cursor = last_ack_seq

            def cleanup() -> None:
                nonlocal rcv_arr
                rcv_arr = None
                gc.collect()
                if wbuf is not None:
                    wbuf.release(actor_id=2, prev_causal_seq=last_ack_seq, runtime=Runtime.PYTHON)
                if arena is not None:
                    arena.close()

            run_phased_worker(warmup, iters, p2w_r, w2p_w, status_w, step, cleanup)
        except Exception:
            rcv_arr = None
            if arena is not None:
                arena.close()
            traceback.print_exc(file=sys.stderr)
            os._exit(1)

    os.close(ready_r)
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    arena = Arena.create(
        str(arena_path),
        arena_bytes_for_payload(payload_bytes),
        ring_capacity=2048,
        seed=0x20261211,
    )
    arena.register_actor(1, Runtime.PYTHON)
    arena.register_actor(2, Runtime.PYTHON)

    pbuf = arena.alloc_array(1, (n_elems,), np.float64, runtime=Runtime.PYTHON)
    pub_arr = pbuf.as_numpy()
    pub_arr[:] = base
    pub_seq, _ = pbuf.publish(actor_id=1, tag="init", runtime=Runtime.PYTHON)
    p_cursor = pub_seq

    sync_write_byte(ready_w)
    os.close(ready_w)

    p_cursor, ready_ev = poll_polydet_event(
        arena,
        actor_id=1,
        cursor=p_cursor,
        predicate=lambda e: e.op == Op.BUF_CONSUME and e.actor_id == 2,
    )
    prev_seq = ready_ev.seq

    def prod_step(r: int, _timed: bool) -> None:
        nonlocal p_cursor, prev_seq
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        pub_arr[0] = exp_first
        pub_arr[-1] = exp_last
        go_seq, _ = arena.log_event(
            actor_id=1,
            op=Op.CUSTOM,
            slot_id=pbuf.slot_id,
            generation=pbuf.generation,
            prev_causal_seq=prev_seq,
            meta=(r, 0),
            tag="go",
            runtime=Runtime.PYTHON,
        )
        p_cursor = go_seq
        p_cursor, ack_ev = poll_polydet_event(
            arena,
            actor_id=1,
            cursor=p_cursor,
            predicate=lambda e: e.op == Op.CUSTOM and e.actor_id == 2,
        )
        if ack_ev.meta[0] != r:
            raise ValueError(f"Expected ACK round {r}, got {ack_ev.meta}")
        prev_seq = ack_ev.seq

    def cleanup() -> None:
        nonlocal pub_arr
        pub_arr = None  # type: ignore[assignment]
        gc.collect()
        p_cursor_end, wrel_ev = poll_polydet_event(
            arena,
            actor_id=1,
            cursor=p_cursor,
            predicate=lambda e: e.op == Op.BUF_RELEASE and e.actor_id == 2,
        )
        _ = p_cursor_end
        pbuf.release(actor_id=1, prev_causal_seq=wrel_ev.seq, runtime=Runtime.PYTHON)
        try:
            if not arena.verify_heap() or arena.stats().active_slots != 0:
                raise RuntimeError("PolyDet Prealloc leaked slots or corrupted heap")
            verify_arena(arena, raise_on_error=True)
        finally:
            arena.close()
            try:
                Arena.unlink(str(arena_path))
            except Exception:
                arena_path.unlink(missing_ok=True)

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, cleanup)


def _fastring_wait_pop(ring: Any, notifier: Any, timeout_ms: int = 5000) -> tuple[int, int, int, int]:
    """Pop next descriptor message, sleeping via eventfd only when ring is empty."""
    while True:
        msg = ring.try_pop_tuple()
        if msg is not None:
            return msg
        if not notifier.wait(ring, timeout_ms=timeout_ms):
            raise TimeoutError("Timed out waiting on PolyDet FastRing + eventfd")


def bench_polydet_fastring(
    payload_bytes: int,
    n_elems: int,
    base: np.ndarray,
    base_sum: float,
    warmup: int,
    iters: int,
    work_dir: Path,
) -> dict[str, Any]:
    """PolyDet (FastRing): lock-free SPSC FastRing + eventfd Notifier over pre-allocated views."""
    import mmap as mmap_mod

    from polydet import Arena, FastRing, Notifier, Op, Runtime, verify_arena

    ring_bytes = FastRing.bytes_for(64)
    req_mm = mmap_mod.mmap(
        -1, ring_bytes, flags=mmap_mod.MAP_SHARED, prot=mmap_mod.PROT_READ | mmap_mod.PROT_WRITE
    )
    ack_mm = mmap_mod.mmap(
        -1, ring_bytes, flags=mmap_mod.MAP_SHARED, prot=mmap_mod.PROT_READ | mmap_mod.PROT_WRITE
    )
    req_ring_init = FastRing.init(req_mm, capacity=64)
    ack_ring_init = FastRing.init(ack_mm, capacity=64)
    req_ring_init.close()
    ack_ring_init.close()

    req_notif = Notifier.create()
    ack_notif = Notifier.create()
    arena_path = work_dir / f"pd_fast_{os.getpid()}.pd"
    ready_r, ready_w = os.pipe()
    pid, fds = spawn_with_pipes()

    if pid == 0:
        os.close(ready_w)
        p2w_r, w2p_w, status_w = close_unused_worker_fds(fds)
        arena: Arena | None = None
        rcv_arr: np.ndarray | None = None
        wbuf: Any = None
        w_req_ring: FastRing | None = None
        w_ack_ring: FastRing | None = None
        w_req_notif: Notifier | None = None
        w_ack_notif: Notifier | None = None
        last_ack_seq = 0
        try:
            w_req_ring = FastRing.attach(req_mm)
            w_ack_ring = FastRing.attach(ack_mm)
            w_req_notif = Notifier.from_fd(req_notif.fd)
            w_ack_notif = Notifier.from_fd(ack_notif.fd)

            sync_read_byte(ready_r)
            os.close(ready_r)

            arena = Arena.open(str(arena_path))
            slot_id, gen, init_seq, _ = _fastring_wait_pop(w_req_ring, w_req_notif)
            wbuf = arena.open_buffer(slot_id, gen, acquire=True)
            rcv_arr = wbuf.as_numpy()
            last_ack_seq, _ = arena.log_event(
                actor_id=2,
                op=Op.BUF_CONSUME,
                slot_id=slot_id,
                generation=gen,
                prev_causal_seq=init_seq,
                meta=(0, 0),
                tag="ready",
                runtime=Runtime.PYTHON,
            )
            w_ack_ring.push(slot_id, gen, 0, 1)
            w_ack_notif.wake(w_ack_ring)

            def step(r: int) -> None:
                assert w_req_ring is not None and w_ack_ring is not None
                assert w_req_notif is not None and w_ack_notif is not None
                assert rcv_arr is not None
                sid, g, seq, _ = _fastring_wait_pop(w_req_ring, w_req_notif)
                if seq != r:
                    raise ValueError(f"Expected round {r}, got FastRing seq {seq}")
                verify_payload_array(rcv_arr, n_elems, base_sum, r)
                w_ack_ring.push(sid, g, r, 1)
                w_ack_notif.wake(w_ack_ring)

            def cleanup() -> None:
                nonlocal rcv_arr
                rcv_arr = None
                gc.collect()
                if w_req_ring is not None:
                    w_req_ring.close()
                if w_ack_ring is not None:
                    w_ack_ring.close()
                if w_req_notif is not None:
                    w_req_notif.close()
                if w_ack_notif is not None:
                    w_ack_notif.close()
                req_mm.close()
                ack_mm.close()
                if wbuf is not None:
                    wbuf.release(actor_id=2, prev_causal_seq=last_ack_seq, runtime=Runtime.PYTHON)
                if arena is not None:
                    arena.close()

            run_phased_worker(warmup, iters, p2w_r, w2p_w, status_w, step, cleanup)
        except Exception:
            rcv_arr = None
            if w_req_ring is not None:
                w_req_ring.close()
            if w_ack_ring is not None:
                w_ack_ring.close()
            if w_req_notif is not None:
                w_req_notif.close()
            if w_ack_notif is not None:
                w_ack_notif.close()
            req_mm.close()
            ack_mm.close()
            if arena is not None:
                arena.close()
            traceback.print_exc(file=sys.stderr)
            os._exit(1)

    os.close(ready_r)
    p2w_w, w2p_r, status_r = close_unused_parent_fds(fds)
    p_req_ring = FastRing.attach(req_mm)
    p_ack_ring = FastRing.attach(ack_mm)

    arena = Arena.create(
        str(arena_path),
        arena_bytes_for_payload(payload_bytes),
        ring_capacity=256,
        seed=0x20261212,
    )
    arena.register_actor(1, Runtime.PYTHON)
    arena.register_actor(2, Runtime.PYTHON)
    pbuf = arena.alloc_array(1, (n_elems,), np.float64, runtime=Runtime.PYTHON)
    pub_arr = pbuf.as_numpy()
    pub_arr[:] = base
    pub_seq, _ = pbuf.publish(actor_id=1, tag="init", runtime=Runtime.PYTHON)

    sync_write_byte(ready_w)
    os.close(ready_w)

    slot_id = pbuf.slot_id
    gen = pbuf.generation
    p_req_ring.push(slot_id, gen, pub_seq, 0)
    req_notif.wake(p_req_ring)
    _, _, ack0, _ = _fastring_wait_pop(p_ack_ring, ack_notif)
    if ack0 != 0:
        raise ValueError(f"Expected ready ack 0, got {ack0}")

    p_cursor = pub_seq

    def prod_step(r: int, _timed: bool) -> None:
        exp_first, exp_last, _, _ = round_expected(base_sum, r)
        pub_arr[0] = exp_first
        pub_arr[-1] = exp_last
        p_req_ring.push(slot_id, gen, r, 0)
        req_notif.wake(p_req_ring)
        _, _, ack_r, _ = _fastring_wait_pop(p_ack_ring, ack_notif)
        if ack_r != r:
            raise ValueError(f"Expected ACK round {r}, got {ack_r}")

    def cleanup() -> None:
        nonlocal pub_arr
        pub_arr = None  # type: ignore[assignment]
        gc.collect()
        p_req_ring.close()
        p_ack_ring.close()
        req_notif.close()
        ack_notif.close()
        req_mm.close()
        ack_mm.close()
        _, wrel_ev = poll_polydet_event(
            arena,
            actor_id=1,
            cursor=p_cursor,
            predicate=lambda e: e.op == Op.BUF_RELEASE and e.actor_id == 2,
        )
        pbuf.release(actor_id=1, prev_causal_seq=wrel_ev.seq, runtime=Runtime.PYTHON)
        try:
            if not arena.verify_heap() or arena.stats().active_slots != 0:
                raise RuntimeError("PolyDet FastRing leaked slots or corrupted heap")
            verify_arena(arena, raise_on_error=True)
        finally:
            arena.close()
            try:
                Arena.unlink(str(arena_path))
            except Exception:
                arena_path.unlink(missing_ok=True)

    return run_phased_producer(pid, warmup, iters, p2w_w, w2p_r, status_r, prod_step, cleanup)


def run_single_case(
    method: str,
    payload_bytes: int,
    warmup: int,
    iters: int,
    work_dir: Path,
) -> dict[str, Any]:
    """Dispatch a single isolated (method, payload_bytes) cross-process benchmark."""
    n_elems = payload_bytes // 8
    base = np.linspace(0.0, 100.0, n_elems, dtype=np.float64)
    base_sum = float(base.sum())

    if method == METHOD_JSON:
        return bench_unix_json(payload_bytes, n_elems, base, base_sum, warmup, iters)
    if method == METHOD_RAW:
        return bench_unix_raw(payload_bytes, n_elems, base, base_sum, warmup, iters)
    if method == METHOD_PIPE:
        return bench_mp_pipe(payload_bytes, n_elems, base, base_sum, warmup, iters)
    if method == METHOD_HTTP:
        return bench_localhost_http(payload_bytes, n_elems, base, base_sum, warmup, iters)
    if method == METHOD_PD_FULL:
        return bench_polydet_full(payload_bytes, n_elems, base, base_sum, warmup, iters, work_dir)
    if method == METHOD_PD_PREALLOC:
        return bench_polydet_prealloc(payload_bytes, n_elems, base, base_sum, warmup, iters, work_dir)
    if method == METHOD_PD_FASTRING:
        return bench_polydet_fastring(payload_bytes, n_elems, base, base_sum, warmup, iters, work_dir)
    raise ValueError(f"Unknown benchmark method: {method!r}")


def format_pyalloc(kib: float) -> str:
    """Format per-round Python heap allocation cleanly in KiB or MiB."""
    if kib >= 1024.0:
        return f"{kib / 1024.0:>6.2f} MiB"
    return f"{kib:>6.1f} KiB"


def format_speedup(base_us: float, target_us: float) -> str:
    """Format P50 latency speedup ratio."""
    if base_us <= 0.0 or target_us <= 0.0:
        return "N/A"
    return f"{base_us / target_us:.2f}x"


def run_isolated_subprocess(
    size_label: str,
    payload_bytes: int,
    method: str,
    warmup: int,
    iters: int,
    work_dir: Path,
) -> CaseResult:
    """Launch a fresh Python interpreter for one case so RSS and GC metrics remain isolated."""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pkg_str = str(PYTHON_PKG_DIR)
    if pkg_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{pkg_str}{os.pathsep}{existing_pp}" if existing_pp else pkg_str

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run-case",
        method,
        str(payload_bytes),
        str(warmup),
        str(iters),
        str(work_dir),
    ]
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Case failed ({size_label} / {method}): rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    lat_ns: list[int] = raw["latencies_ns"]
    sorted_us = sorted(ns / 1_000.0 for ns in lat_ns)
    p50_us = percentile(sorted_us, 50.0)
    p95_us = percentile(sorted_us, 95.0)
    mean_us = statistics.fmean(sorted_us)
    total_s = sum(lat_ns) / 1_000_000_000.0
    mib_per_s = (len(lat_ns) * payload_bytes / (1024.0 * 1024.0)) / total_s if total_s > 0 else 0.0

    return CaseResult(
        size_label=size_label,
        payload_bytes=payload_bytes,
        method=method,
        iters=len(lat_ns),
        p50_us=p50_us,
        p95_us=p95_us,
        mean_us=mean_us,
        mib_per_s=mib_per_s,
        peak_rss_mib=float(raw["peak_rss_mib"]),
        gc_colls=int(raw["gc_colls"]),
        pyalloc_peak_kib=float(raw["pyalloc_peak_kib"]),
    )


def print_comparison_table(results: list[CaseResult], elapsed_s: float, work_dir: Path) -> None:
    """Print formatted comparison table with speedups, Peak RSS, and GC/PyAlloc metrics."""
    by_size: dict[str, list[CaseResult]] = {}
    for res in results:
        by_size.setdefault(res.size_label, []).append(res)

    width = 132
    print(f"PolyDet Cross-Process A/B IPC Benchmark (temp dir: {work_dir})")
    print("=" * width)
    header = (
        f"{'Size':<7} | {'Method':<19} | {'Iters':>5} | {'P50 (us)':>10} | {'P95 (us)':>10} | "
        f"{'MiB/s':>9} | {'vs JSON':>8} | {'vs Raw':>7} | {'Peak RSS':>10} | {'GC':>3} | {'PyAlloc/it':>10}"
    )
    print(header)
    print("-" * width)

    for size_label, _, _ in WORKLOADS:
        rows = by_size[size_label]
        by_method = {r.method: r for r in rows}
        json_p50 = by_method[METHOD_JSON].p50_us
        raw_p50 = by_method[METHOD_RAW].p50_us
        for r in rows:
            sp_json = format_speedup(json_p50, r.p50_us)
            sp_raw = format_speedup(raw_p50, r.p50_us)
            rss_str = f"{r.peak_rss_mib:>6.1f} MiB"
            alloc_str = format_pyalloc(r.pyalloc_peak_kib)
            print(
                f"{r.size_label:<7} | {r.method:<19} | {r.iters:>5} | {r.p50_us:>10.2f} | "
                f"{r.p95_us:>10.2f} | {r.mib_per_s:>9.2f} | {sp_json:>8} | {sp_raw:>7} | "
                f"{rss_str:>10} | {r.gc_colls:>3} | {alloc_str:>10}"
            )
        print("-" * width)

    print("Methodology & Verification:")
    print("  - Every case runs in an isolated subprocess pair (Producer + forked Worker, 2 OS processes).")
    print("  - Every round updates endpoints (first, last) and verifies len, endpoints, and full float64 sum.")
    print("  - Speedups are P50 latency ratios; Peak RSS = Producer + Worker VmHWM before tracemalloc probe.")
    print("  - GC = collections during timed rounds; PyAlloc/it = peak PyMalloc bytes in 1 post-timing probe.")
    print(f"  - PolyDet (Full+CRC): alloc_array + memcpy + CRC32C publish + verify_crc + as_numpy() + release.")
    print(f"  - PolyDet (Prealloc): pre-allocated /dev/shm as_numpy() views + O(1) Op.CUSTOM causal handoff.")
    print(f"  - PolyDet (FastRing): lock-free SPSC FastRing + eventfd Notifier over pre-allocated views.")
    print(f"Total benchmark runtime: {elapsed_s:.2f}s | Temp dir residual: {dir_size_mib(work_dir):.2f} MiB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PolyDet vs IPC Baselines Benchmark")
    parser.add_argument("--run-case", nargs=5, metavar=("METHOD", "BYTES", "WARMUP", "ITERS", "WORKDIR"))
    args = parser.parse_args(argv)

    if args.run_case is not None:
        method, bytes_s, warmup_s, iters_s, workdir_s = args.run_case
        res = run_single_case(
            method=method,
            payload_bytes=int(bytes_s),
            warmup=int(warmup_s),
            iters=int(iters_s),
            work_dir=Path(workdir_s),
        )
        print(json.dumps(res))
        return 0

    t_start = time.monotonic()
    results: list[CaseResult] = []
    with create_temp_dir("polydet_vs_bench_") as tmp_dir:
        work_dir = Path(tmp_dir)
        for size_label, payload_bytes, per_method in WORKLOADS:
            for method in METHODS_ORDER:
                warmup, iters = per_method[method]
                results.append(
                    run_isolated_subprocess(
                        size_label=size_label,
                        payload_bytes=payload_bytes,
                        method=method,
                        warmup=warmup,
                        iters=iters,
                        work_dir=work_dir,
                    )
                )
        elapsed_s = time.monotonic() - t_start
        print_comparison_table(results, elapsed_s, work_dir)
        residual = dir_size_mib(work_dir)
        if residual != 0.0:
            raise RuntimeError(f"Temp directory not clean after benchmark: {residual:.4f} MiB")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

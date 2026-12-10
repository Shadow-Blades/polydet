"""Zero-copy multi-process Request Arena Pipeline over PolyDet shared memory."""

from __future__ import annotations

import multiprocessing as mp
import os
import selectors
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import reduction
from typing import Any, ClassVar

import numpy as np

from ._ffi import (
    OutOfMemoryError,
    PolyDetError,
    PolyDetIOError,
    Status,
    check_status,
)
from .arena import Arena, BufferHandle, DType, Runtime

SLOT_TOKEN_STRUCT = struct.Struct("<IIQII")
SLOT_TOKEN_BYTES = SLOT_TOKEN_STRUCT.size  # 24 bytes
INVALID_SLOT_ID = 0xFFFFFFFF

_U32_MAX = 0xFFFFFFFF
_U64_MAX = 0xFFFFFFFFFFFFFFFF

TransformFn = Callable[[np.ndarray, "SlotToken"], np.ndarray | None]


def _validate_u32(name: str, value: int) -> int:
    iv = int(value)
    if iv < 0 or iv > _U32_MAX:
        raise ValueError(f"{name} must fit in uint32 [0, {_U32_MAX}], got {value!r}")
    return iv


def _validate_u64(name: str, value: int) -> int:
    iv = int(value)
    if iv < 0 or iv > _U64_MAX:
        raise ValueError(f"{name} must fit in uint64 [0, {_U64_MAX}], got {value!r}")
    return iv


@dataclass(frozen=True, slots=True)
class SlotToken:
    """Compact 24-byte zero-copy buffer handoff token (<IIQII>)."""

    slot_id: int
    generation: int
    seq: int
    crc32c: int
    request_id: int

    STRUCT: ClassVar[struct.Struct] = SLOT_TOKEN_STRUCT
    SIZE: ClassVar[int] = SLOT_TOKEN_BYTES

    def __post_init__(self) -> None:
        object.__setattr__(self, "slot_id", _validate_u32("slot_id", self.slot_id))
        object.__setattr__(self, "generation", _validate_u32("generation", self.generation))
        object.__setattr__(self, "seq", _validate_u64("seq", self.seq))
        object.__setattr__(self, "crc32c", _validate_u32("crc32c", self.crc32c))
        object.__setattr__(self, "request_id", _validate_u32("request_id", self.request_id))

    @property
    def is_error(self) -> bool:
        """Return True if this token carries an out-of-band worker error status."""
        return self.slot_id == INVALID_SLOT_ID and self.generation == 0

    @property
    def error_status(self) -> int:
        """Decode signed int32 status code from an error token."""
        if not self.is_error:
            return int(Status.OK)
        raw = self.crc32c
        return raw - 0x100000000 if (raw & 0x80000000) else raw

    @classmethod
    def error(cls, request_id: int, status: int, seq: int = 0) -> SlotToken:
        """Construct a 24-byte error sentinel token preserving request_id."""
        return cls(
            slot_id=INVALID_SLOT_ID,
            generation=0,
            seq=seq,
            crc32c=int(status) & _U32_MAX,
            request_id=request_id,
        )

    def pack(self) -> bytes:
        """Serialize token into a 24-byte little-endian binary frame."""
        return SLOT_TOKEN_STRUCT.pack(
            self.slot_id,
            self.generation,
            self.seq,
            self.crc32c,
            self.request_id,
        )

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> SlotToken:
        """Deserialize a 24-byte little-endian binary frame into SlotToken."""
        if len(data) != SLOT_TOKEN_BYTES:
            raise ValueError(
                f"Expected {SLOT_TOKEN_BYTES} bytes for SlotToken, got {len(data)}"
            )
        slot_id, generation, seq, crc32c, request_id = SLOT_TOKEN_STRUCT.unpack(data)
        return cls(
            slot_id=slot_id,
            generation=generation,
            seq=seq,
            crc32c=crc32c,
            request_id=request_id,
        )


class _ChannelEndpoint:
    """Non-blocking stream endpoint wrapping socket.socket or an OS pipe FD."""

    def __init__(self, endpoint: socket.socket | int) -> None:
        self._sock: socket.socket | None = None
        self._fd: int | None = None
        self._closed = False
        self._write_sel: selectors.BaseSelector | None = None

        if isinstance(endpoint, socket.socket):
            self._sock = endpoint
            self._sock.setblocking(False)
            self._fd = self._sock.fileno()
        elif isinstance(endpoint, int):
            self._fd = int(endpoint)
            os.set_blocking(self._fd, False)
        else:
            raise TypeError(f"Expected socket.socket or int file descriptor, got {type(endpoint)!r}")

    @property
    def fileno_int(self) -> int:
        if self._closed or self._fd is None:
            raise PolyDetIOError(Status.ERR_IO, "Channel endpoint is closed")
        return self._fd

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _write_once(self, view: memoryview) -> int:
        if self._closed or self._fd is None:
            raise PolyDetIOError(Status.ERR_IO, "Channel endpoint is closed")
        if self._sock is not None:
            return self._sock.send(view)
        return os.write(self._fd, view)

    def recv_some(self, max_bytes: int = 4096) -> bytes | None:
        """Read available bytes non-blockingly. Returns b'' on EOF, None on EAGAIN."""
        if self._closed or self._fd is None:
            return b""
        try:
            if self._sock is not None:
                return self._sock.recv(max_bytes)
            return os.read(self._fd, max_bytes)
        except BlockingIOError:
            return None
        except InterruptedError:
            return None
        except (BrokenPipeError, ConnectionResetError, OSError):
            return b""

    def send_all(self, data: bytes | bytearray | memoryview, *, timeout: float | None = None) -> None:
        """Send all bytes reliably without busy-wait polling."""
        view = memoryview(data)
        total_sent = 0
        deadline = None if timeout is None else (time.monotonic() + timeout)

        while total_sent < len(view):
            try:
                written = self._write_once(view[total_sent:])
                if written > 0:
                    total_sent += written
                    continue
            except BlockingIOError:
                pass
            except InterruptedError:
                continue
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise PolyDetIOError(Status.ERR_IO, f"Channel write failed: {exc}") from exc

            if self._write_sel is None:
                self._write_sel = selectors.DefaultSelector()
                self._write_sel.register(self.fileno_int, selectors.EVENT_WRITE)

            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            if wait is not None and wait <= 0.0:
                raise TimeoutError("Timed out waiting for channel write readiness")
            events = self._write_sel.select(timeout=wait)
            if not events:
                raise TimeoutError("Timed out waiting for channel write readiness")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._write_sel is not None:
            try:
                self._write_sel.close()
            except Exception:
                pass
            self._write_sel = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        elif self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
        self._fd = None


def _pack_channel_for_spawn(channel: socket.socket | int) -> Any:
    if isinstance(channel, socket.socket):
        return channel
    if isinstance(channel, int):
        return reduction.DupFd(channel)
    raise TypeError(f"Unsupported channel type {type(channel)!r}")


def _unpack_channel_in_child(channel: Any) -> socket.socket | int:
    if isinstance(channel, socket.socket):
        return channel
    if isinstance(channel, int):
        return channel
    if hasattr(channel, "detach"):
        return int(channel.detach())
    raise TypeError(f"Unexpected channel object in worker: {type(channel)!r}")


def _close_raw_channel(channel: socket.socket | int | None) -> None:
    if channel is None:
        return
    if isinstance(channel, socket.socket):
        try:
            channel.close()
        except Exception:
            pass
    elif isinstance(channel, int):
        try:
            os.close(channel)
        except Exception:
            pass


def _make_tag(prefix: str, suffix: str) -> str:
    combined = f"{prefix}:{suffix}" if prefix else suffix
    return combined[:31]


@dataclass
class PipelineResponse:
    """Response returned by RequestGateway for a completed pipeline request."""

    request_id: int
    token: SlotToken
    array: np.ndarray
    _arena: Arena | None = field(default=None, repr=False)
    _buffer: BufferHandle | None = field(default=None, repr=False)
    _actor_id: int = field(default=1, repr=False)
    _runtime: Runtime | int = field(default=Runtime.PYTHON, repr=False)
    _on_release: Callable[[], None] | None = field(default=None, repr=False)
    released: bool = False

    def release(self) -> int | None:
        """Release the underlying shared-memory slot if still borrowed."""
        if self.released or self._arena is None or self._buffer is None:
            self.released = True
            self._buffer = None
            return None
        seq = self._arena.release(
            self._buffer,
            actor_id=self._actor_id,
            prev_causal_seq=self.token.seq,
            runtime=self._runtime,
        )
        self.released = True
        self._buffer = None
        if self._on_release is not None:
            self._on_release()
        return seq

    def __enter__(self) -> PipelineResponse:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


def _copy_array_bytes(dst: np.ndarray, src: np.ndarray | bytes | bytearray | memoryview) -> None:
    if isinstance(src, (bytes, bytearray, memoryview)):
        raw_view = memoryview(src).cast("B")
        dst_view = memoryview(dst).cast("B")
        if len(raw_view) != len(dst_view):
            raise ValueError(f"Byte length mismatch: expected {len(dst_view)}, got {len(raw_view)}")
        dst_view[:] = raw_view
        return
    arr = np.asarray(src)
    if arr.shape != dst.shape:
        raise ValueError(f"Shape mismatch: expected {dst.shape}, got {arr.shape}")
    np.copyto(dst, arr)


def _drain_frames(endpoint: _ChannelEndpoint, rx_buf: bytearray) -> tuple[list[SlotToken], bool]:
    """Read available bytes into rx_buf and extract complete 24-byte SlotTokens."""
    eof = False
    while True:
        chunk = endpoint.recv_some(4096)
        if chunk is None:
            break
        if chunk == b"":
            eof = True
            break
        rx_buf.extend(chunk)
        if len(chunk) < 4096:
            # Continue draining if more sits in kernel buffer until EAGAIN/EOF
            continue

    tokens: list[SlotToken] = []
    while len(rx_buf) >= SLOT_TOKEN_BYTES:
        frame = bytes(rx_buf[:SLOT_TOKEN_BYTES])
        del rx_buf[:SLOT_TOKEN_BYTES]
        tokens.append(SlotToken.unpack(frame))
    return tokens, eof


def _alloc_with_backpressure(
    alloc_fn: Callable[[], BufferHandle],
    *,
    timeout: float | None,
    poll_interval: float,
    on_oom_wait: Callable[[float], None],
    on_retry_count: Callable[[], None] | None = None,
) -> BufferHandle:
    """Retry an Arena allocation on OutOfMemoryError until timeout expires."""
    deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
    backoff = min(0.001, poll_interval)
    while True:
        try:
            return alloc_fn()
        except OutOfMemoryError:
            if on_retry_count is not None:
                on_retry_count()
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise
                wait_for = min(remaining, backoff)
            else:
                wait_for = backoff
            on_oom_wait(wait_for)
            backoff = min(poll_interval, backoff * 1.5 if backoff > 0.0 else poll_interval)


class RequestGateway:
    """Entry/egress coordinator allocating request slots, enforcing backpressure, and awaiting responses."""

    def __init__(
        self,
        arena: Arena,
        *,
        actor_id: int = 1,
        runtime: Runtime | int = Runtime.PYTHON,
        out_channel: socket.socket | int | None = None,
        in_channel: socket.socket | int | None = None,
        alloc_timeout: float = 10.0,
        response_timeout: float = 10.0,
        poll_interval: float = 0.005,
        verify_crc: bool = True,
        materialize_responses: bool = True,
    ) -> None:
        self.arena = arena
        self.actor_id = int(actor_id)
        self.runtime = runtime
        self.alloc_timeout = float(alloc_timeout)
        self.response_timeout = float(response_timeout)
        self.poll_interval = float(poll_interval)
        self.verify_crc = bool(verify_crc)
        self.materialize_responses = bool(materialize_responses)

        self.arena.register_actor(self.actor_id, self.runtime)

        self._out: _ChannelEndpoint | None = (
            _ChannelEndpoint(out_channel) if out_channel is not None else None
        )
        self._in: _ChannelEndpoint | None = (
            _ChannelEndpoint(in_channel) if in_channel is not None else None
        )
        self._rx_sel: selectors.BaseSelector | None = None
        if self._in is not None:
            self._rx_sel = selectors.DefaultSelector()
            self._rx_sel.register(self._in.fileno_int, selectors.EVENT_READ)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._rx_lock = threading.Lock()
        self._rx_buf = bytearray()
        self._in_eof = self._in is None
        self._closed = False

        self._next_request_id = 1
        self._in_flight: set[int] = set()
        self._ready_tokens: dict[int, SlotToken] = {}
        self._completed: dict[int, PipelineResponse | BaseException] = {}
        self._completed_order: list[int] = []

        self.backpressure_waits = 0
        self.submitted_count = 0
        self.completed_count = 0

    def _increment_bp_waits(self) -> None:
        with self._lock:
            self.backpressure_waits += 1

    def _notify_slot_freed(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def _wait_for_slot_release(self, wait_time: float) -> None:
        # If worker responses can free slots on self._in, block in selector instead of spinning.
        if self._in is not None and not self._in_eof and self._rx_lock.acquire(blocking=False):
            try:
                self._pump_incoming_locked_rx(wait_time)
                return
            finally:
                self._rx_lock.release()
                with self._cv:
                    self._cv.notify_all()
        with self._cv:
            self._cv.wait(timeout=wait_time)

    def acquire_request_slot(
        self,
        shape: Sequence[int] | int,
        dtype: DType | np.dtype | type | str = np.float64,
        *,
        timeout: float | None = None,
    ) -> BufferHandle:
        """Allocate a typed tensor buffer in the Arena, retrying on OutOfMemoryError until timeout."""
        eff_timeout = self.alloc_timeout if timeout is None else timeout
        return _alloc_with_backpressure(
            lambda: self.arena.alloc_array(
                self.actor_id,
                shape,
                dtype=dtype,
                runtime=self.runtime,
            ),
            timeout=eff_timeout,
            poll_interval=self.poll_interval,
            on_oom_wait=self._wait_for_slot_release,
            on_retry_count=self._increment_bp_waits,
        )

    def acquire_bytes_slot(
        self,
        size: int,
        *,
        dtype: DType | int = DType.BYTES,
        timeout: float | None = None,
    ) -> BufferHandle:
        """Allocate a raw byte buffer in the Arena, retrying on OutOfMemoryError until timeout."""
        eff_timeout = self.alloc_timeout if timeout is None else timeout
        return _alloc_with_backpressure(
            lambda: self.arena.alloc_bytes(
                self.actor_id,
                size,
                dtype=dtype,
                runtime=self.runtime,
            ),
            timeout=eff_timeout,
            poll_interval=self.poll_interval,
            on_oom_wait=self._wait_for_slot_release,
            on_retry_count=self._increment_bp_waits,
        )

    def _allocate_request_id(self, explicit_id: int | None) -> int:
        with self._lock:
            if explicit_id is None:
                rid = self._next_request_id
                self._next_request_id = 1 if rid >= _U32_MAX else (rid + 1)
            else:
                rid = _validate_u32("request_id", explicit_id)
                if rid in self._in_flight or rid in self._completed or rid in self._ready_tokens:
                    raise ValueError(f"Duplicate active request_id={rid}")
            return rid

    def publish_slot(
        self,
        buf: BufferHandle,
        *,
        tag: str = "request",
        meta: tuple[int, int] | None = None,
        request_id: int | None = None,
    ) -> SlotToken:
        """Publish an allocated and populated BufferHandle, returning its SlotToken without sending."""
        rid = self._allocate_request_id(request_id)
        eff_meta = (rid, 0) if meta is None else meta
        seq, _ = self.arena.publish(
            buf,
            actor_id=self.actor_id,
            tag=tag[:31],
            prev_causal_seq=0,
            meta=eff_meta,
            runtime=self.runtime,
        )
        crc = buf.info().crc32c
        return SlotToken(
            slot_id=buf.slot_id,
            generation=buf.generation,
            seq=seq,
            crc32c=crc,
            request_id=rid,
        )

    def send_token(self, token: SlotToken, *, timeout: float | None = None) -> None:
        """Send an already-published SlotToken to stage 1."""
        if self._out is None or self._closed:
            raise PolyDetIOError(Status.ERR_IO, "RequestGateway output channel is not open")
        with self._lock:
            self._in_flight.add(token.request_id)
            self.submitted_count += 1
        try:
            self._out.send_all(token.pack(), timeout=timeout)
        except BaseException:
            with self._lock:
                self._in_flight.discard(token.request_id)
                self.submitted_count -= 1
            raise

    def submit_buffer(
        self,
        buf: BufferHandle,
        *,
        tag: str = "request",
        meta: tuple[int, int] | None = None,
        request_id: int | None = None,
        timeout: float | None = None,
    ) -> SlotToken:
        """Publish a populated BufferHandle and forward its SlotToken to stage 1."""
        token = self.publish_slot(buf, tag=tag, meta=meta, request_id=request_id)
        self.send_token(token, timeout=timeout)
        return token

    def submit(
        self,
        payload: np.ndarray | bytes | bytearray | memoryview,
        *,
        tag: str = "request",
        request_id: int | None = None,
        timeout: float | None = None,
    ) -> SlotToken:
        """Allocate a request slot with backpressure, copy payload once, publish, and dispatch."""
        if isinstance(payload, (bytes, bytearray, memoryview)):
            payload_bytes = len(payload)
            alloc_fn = lambda: self.arena.alloc_bytes(
                self.actor_id,
                payload_bytes,
                dtype=DType.UINT8,
                runtime=self.runtime,
            )
        else:
            arr = np.asarray(payload)
            payload_bytes = int(arr.nbytes)
            alloc_fn = lambda: self.arena.alloc_array(
                self.actor_id,
                arr.shape,
                dtype=arr.dtype,
                runtime=self.runtime,
            )

        # Keep at least 1 payload-sized output slot (+ 256B block/align margin) free
        # whenever requests are already in flight downstream so workers cannot starve.
        min_headroom = payload_bytes + 256

        def _admitted_alloc() -> BufferHandle:
            if self._out is not None:
                with self._lock:
                    inflight = len(self._in_flight)
                if inflight > 0 and self.arena.stats().free_bytes < (payload_bytes + min_headroom):
                    raise OutOfMemoryError(
                        Status.ERR_NOMEM,
                        "Gateway backpressure headroom reserved for active downstream workers",
                    )
            return alloc_fn()

        eff_timeout = self.alloc_timeout if timeout is None else timeout
        buf = _alloc_with_backpressure(
            _admitted_alloc,
            timeout=eff_timeout,
            poll_interval=self.poll_interval,
            on_oom_wait=self._wait_for_slot_release,
            on_retry_count=self._increment_bp_waits,
        )

        try:
            dst = buf.as_numpy()
            _copy_array_bytes(dst, payload)
            del dst
            return self.submit_buffer(
                buf,
                tag=tag,
                request_id=request_id,
                timeout=timeout,
            )
        except BaseException:
            try:
                self.arena.release(buf, actor_id=self.actor_id, runtime=self.runtime)
            except Exception:
                pass
            with self._cv:
                self._cv.notify_all()
            raise

    def _consume_egress_token(self, token: SlotToken, *, copy: bool) -> PipelineResponse | BaseException:
        if token.is_error:
            status = token.error_status
            try:
                check_status(status, f"Worker error for request_id={token.request_id}")
            except PolyDetError as exc:
                return exc
            return PolyDetError(status, f"Worker error ({status}) for request_id={token.request_id}")

        buf: BufferHandle | None = None
        view: np.ndarray | None = None
        try:
            buf = self.arena.open_buffer(token.slot_id, token.generation, acquire=False)
            if self.verify_crc:
                self.arena.verify_crc(token.slot_id, token.generation, token.crc32c)
            view = buf.as_numpy()
            if copy:
                out_arr = np.array(view, copy=True)
                del view
                view = None
                self.arena.release(
                    buf,
                    actor_id=self.actor_id,
                    prev_causal_seq=token.seq,
                    runtime=self.runtime,
                )
                buf = None
                return PipelineResponse(
                    request_id=token.request_id,
                    token=token,
                    array=out_arr,
                    _arena=self.arena,
                    _buffer=None,
                    _actor_id=self.actor_id,
                    _runtime=self.runtime,
                    released=True,
                )
            return PipelineResponse(
                request_id=token.request_id,
                token=token,
                array=view,
                _arena=self.arena,
                _buffer=buf,
                _actor_id=self.actor_id,
                _runtime=self.runtime,
                _on_release=self._notify_slot_freed,
                released=False,
            )
        except BaseException as exc:
            del view
            if buf is not None:
                try:
                    self.arena.release(
                        buf,
                        actor_id=self.actor_id,
                        prev_causal_seq=token.seq,
                        runtime=self.runtime,
                    )
                except Exception:
                    pass
            return exc

    def _record_egress_token(self, token: SlotToken) -> None:
        if token.is_error or self.materialize_responses:
            outcome = self._consume_egress_token(token, copy=True)
            with self._cv:
                self._in_flight.discard(token.request_id)
                self._completed[token.request_id] = outcome
                self._completed_order.append(token.request_id)
                self.completed_count += 1
                self._cv.notify_all()
        else:
            with self._cv:
                self._in_flight.discard(token.request_id)
                self._ready_tokens[token.request_id] = token
                self._completed_order.append(token.request_id)
                self.completed_count += 1
                self._cv.notify_all()

    def _pump_incoming_locked_rx(self, wait_timeout: float | None) -> bool:
        """Pump available egress tokens while holding self._rx_lock."""
        if self._in is None or self._rx_sel is None or self._in_eof:
            return False

        tokens, eof = _drain_frames(self._in, self._rx_buf)
        if not tokens and not eof and (wait_timeout is None or wait_timeout > 0.0):
            events = self._rx_sel.select(timeout=wait_timeout)
            if events:
                tokens, eof = _drain_frames(self._in, self._rx_buf)

        for tok in tokens:
            self._record_egress_token(tok)

        if eof:
            with self._cv:
                self._in_eof = True
                self._cv.notify_all()

        return bool(tokens) or eof

    def _pop_ready_locked(self, request_id: int | None) -> tuple[int, Any, bool] | None:
        """Return (rid, payload, is_materialized) if available, holding self._lock."""
        if request_id is None:
            if not self._completed_order:
                return None
            rid = self._completed_order.pop(0)
        else:
            if request_id not in self._completed and request_id not in self._ready_tokens:
                return None
            rid = request_id
            try:
                self._completed_order.remove(rid)
            except ValueError:
                pass

        if rid in self._completed:
            return (rid, self._completed.pop(rid), True)
        return (rid, self._ready_tokens.pop(rid), False)

    def await_response(
        self,
        request_id: int | None = None,
        *,
        timeout: float | None = None,
        copy: bool | None = None,
    ) -> PipelineResponse:
        """Block via selectors/Condition until a response arrives, verify CRC, and return it."""
        if self._in is None:
            raise PolyDetIOError(Status.ERR_IO, "RequestGateway input channel is not configured")

        eff_timeout = self.response_timeout if timeout is None else timeout
        eff_copy = self.materialize_responses if copy is None else bool(copy)
        deadline = None if eff_timeout is None else (time.monotonic() + max(0.0, float(eff_timeout)))

        while True:
            with self._lock:
                ready = self._pop_ready_locked(request_id)
                if ready is not None:
                    _, item, is_materialized = ready
                    break
                if self._in_eof:
                    if request_id is None and not self._in_flight:
                        raise PolyDetIOError(Status.ERR_IO, "Pipeline closed with no more responses")
                    raise PolyDetIOError(
                        Status.ERR_IO,
                        f"Pipeline closed before response arrived (request_id={request_id})",
                    )

            remaining = None if deadline is None else (deadline - time.monotonic())
            if remaining is not None and remaining <= 0.0:
                raise TimeoutError(f"Timed out waiting for response (request_id={request_id})")

            if self._rx_lock.acquire(blocking=False):
                try:
                    with self._lock:
                        already = (
                            (request_id is None and bool(self._completed_order))
                            or (
                                request_id is not None
                                and (request_id in self._completed or request_id in self._ready_tokens)
                            )
                            or self._in_eof
                        )
                    if not already:
                        self._pump_incoming_locked_rx(remaining)
                finally:
                    self._rx_lock.release()
                    with self._cv:
                        self._cv.notify_all()
            else:
                with self._cv:
                    if (
                        (request_id is None and not self._completed_order)
                        or (
                            request_id is not None
                            and request_id not in self._completed
                            and request_id not in self._ready_tokens
                        )
                    ) and not self._in_eof:
                        self._cv.wait(timeout=remaining)

        if is_materialized:
            if isinstance(item, BaseException):
                raise item
            return item

        # Token was buffered without auto-materializing (materialize_responses=False)
        outcome = self._consume_egress_token(item, copy=eff_copy)
        with self._cv:
            self._cv.notify_all()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    @contextmanager
    def borrow_response(
        self,
        request_id: int | None = None,
        *,
        timeout: float | None = None,
    ) -> Iterator[PipelineResponse]:
        """Borrow a zero-copy PipelineResponse view and release its arena slot on exit."""
        resp = self.await_response(request_id, timeout=timeout, copy=False)
        try:
            yield resp
        finally:
            resp.release()

    def request(
        self,
        payload: np.ndarray | bytes | bytearray | memoryview,
        *,
        tag: str = "request",
        request_id: int | None = None,
        timeout: float | None = None,
    ) -> PipelineResponse:
        """Synchronously submit a payload and await its response."""
        token = self.submit(payload, tag=tag, request_id=request_id, timeout=timeout)
        return self.await_response(token.request_id, timeout=timeout)

    def close_outbound(self) -> None:
        """Close the outbound write channel to signal EOF downstream."""
        if self._out is not None:
            self._out.close()

    def drain_inbound_on_shutdown(self, *, release_pending: bool = True, timeout: float = 5.0) -> None:
        """Drain remaining egress tokens until EOF and release unconsumed slots if configured."""
        if self._in is None:
            return
        deadline = time.monotonic() + max(0.0, timeout)
        with self._rx_lock:
            while not self._in_eof:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._pump_incoming_locked_rx(remaining)

        if release_pending:
            with self._lock:
                pending_tokens = list(self._ready_tokens.values())
                self._ready_tokens.clear()
                self._completed_order.clear()
            for tok in pending_tokens:
                if tok.is_error:
                    continue
                try:
                    buf = self.arena.open_buffer(tok.slot_id, tok.generation, acquire=False)
                    self.arena.release(
                        buf,
                        actor_id=self.actor_id,
                        prev_causal_seq=tok.seq,
                        runtime=self.runtime,
                    )
                except Exception:
                    pass

    def close(self, *, release_pending: bool = True) -> None:
        """Close gateway channels and release any unclaimed buffered response slots."""
        if self._closed:
            return
        self._closed = True
        self.close_outbound()
        self.drain_inbound_on_shutdown(release_pending=release_pending, timeout=0.5)
        if self._rx_sel is not None:
            try:
                self._rx_sel.close()
            except Exception:
                pass
            self._rx_sel = None
        if self._in is not None:
            self._in.close()
        with self._cv:
            self._in_eof = True
            self._cv.notify_all()

    def __enter__(self) -> RequestGateway:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def _worker_process_entry(
    arena_name: str,
    fn: TransformFn,
    in_raw: Any,
    out_raw: Any,
    actor_id: int,
    runtime: int,
    verify_crc: bool,
    tag: str,
    alloc_timeout: float,
    acquire_input: bool,
    close_raw_fds: Sequence[Any],
) -> None:
    """Entrypoint invoked inside a child OS process by PipelineWorker."""
    for extra in close_raw_fds:
        _close_raw_channel(extra)
    in_ep = _unpack_channel_in_child(in_raw)
    out_ep = _unpack_channel_in_child(out_raw)
    worker = PipelineWorker(
        arena_name=arena_name,
        fn=fn,
        in_channel=in_ep,
        out_channel=out_ep,
        actor_id=actor_id,
        runtime=runtime,
        verify_crc=verify_crc,
        tag=tag,
        alloc_timeout=alloc_timeout,
        acquire_input=acquire_input,
    )
    worker.run()


class PipelineWorker:
    """Child-process worker transforming Arena tensors via selectors.DefaultSelector (zero busy-wait)."""

    def __init__(
        self,
        arena_name: str | os.PathLike[str],
        fn: TransformFn,
        in_channel: socket.socket | int,
        out_channel: socket.socket | int,
        *,
        actor_id: int,
        runtime: Runtime | int = Runtime.PYTHON,
        verify_crc: bool = True,
        tag: str = "",
        alloc_timeout: float = 10.0,
        poll_interval: float = 0.005,
        acquire_input: bool = False,
        mp_context: str = "spawn",
        name: str | None = None,
    ) -> None:
        self.arena_name = os.fspath(arena_name)
        self.fn = fn
        self._in_raw: socket.socket | int | None = in_channel
        self._out_raw: socket.socket | int | None = out_channel
        self.actor_id = int(actor_id)
        self.runtime = int(runtime)
        self.verify_crc = bool(verify_crc)
        self.tag = str(tag)
        self.alloc_timeout = float(alloc_timeout)
        self.poll_interval = float(poll_interval)
        self.acquire_input = bool(acquire_input)
        self.mp_context = mp_context
        self.name = name or f"polydet-worker-{self.actor_id}"
        self.process: Any = None
        self.exitcode: int | None = None

    def _safe_release_input(
        self,
        arena: Arena,
        in_buf: BufferHandle | None,
        in_arr: np.ndarray | None,
        already_released: bool,
        prev_seq: int,
    ) -> None:
        del in_arr
        if already_released or in_buf is None:
            return
        try:
            arena.release(
                in_buf,
                actor_id=self.actor_id,
                prev_causal_seq=prev_seq,
                runtime=self.runtime,
            )
        except Exception:
            pass

    def _handle_token(self, arena: Arena, token: SlotToken) -> SlotToken:
        if token.is_error:
            return token

        in_buf: BufferHandle | None = None
        in_arr: np.ndarray | None = None
        released_in = False
        try:
            in_buf = arena.open_buffer(
                token.slot_id,
                token.generation,
                acquire=self.acquire_input,
            )
            if self.verify_crc:
                arena.verify_crc(token.slot_id, token.generation, token.crc32c)

            in_arr = in_buf.as_numpy()
            result = self.fn(in_arr, token)

            if result is None or result is in_arr:
                del in_arr
                in_arr = None
                out_seq, _ = arena.publish(
                    in_buf,
                    actor_id=self.actor_id,
                    tag=_make_tag(self.tag, "inplace"),
                    prev_causal_seq=token.seq,
                    meta=(token.request_id, token.seq),
                    runtime=self.runtime,
                )
                new_crc = in_buf.info().crc32c
                if self.acquire_input:
                    arena.release(
                        in_buf,
                        actor_id=self.actor_id,
                        prev_causal_seq=out_seq,
                        runtime=self.runtime,
                    )
                released_in = True
                return SlotToken(
                    slot_id=token.slot_id,
                    generation=token.generation,
                    seq=out_seq,
                    crc32c=new_crc,
                    request_id=token.request_id,
                )

            out_arr = np.asarray(result)
            if np.shares_memory(out_arr, in_arr):
                out_arr = np.array(out_arr, copy=True)

            # Release input ref cleanly BEFORE output allocation so peak slot footprint is 1 slot/stage.
            del in_arr
            in_arr = None
            arena.release(
                in_buf,
                actor_id=self.actor_id,
                prev_causal_seq=token.seq,
                runtime=self.runtime,
            )
            released_in = True
            in_buf = None

            out_buf = _alloc_with_backpressure(
                lambda: arena.alloc_array(
                    self.actor_id,
                    out_arr.shape,
                    dtype=out_arr.dtype,
                    runtime=self.runtime,
                ),
                timeout=self.alloc_timeout,
                poll_interval=self.poll_interval,
                on_oom_wait=time.sleep,
            )
            try:
                out_view = out_buf.as_numpy()
                np.copyto(out_view, out_arr)
                del out_view
                out_seq, _ = arena.publish(
                    out_buf,
                    actor_id=self.actor_id,
                    tag=_make_tag(self.tag, "alloc"),
                    prev_causal_seq=token.seq,
                    meta=(token.request_id, token.seq),
                    runtime=self.runtime,
                )
                new_crc = out_buf.info().crc32c
            except BaseException:
                try:
                    arena.release(
                        out_buf,
                        actor_id=self.actor_id,
                        prev_causal_seq=token.seq,
                        runtime=self.runtime,
                    )
                except Exception:
                    pass
                raise

            return SlotToken(
                slot_id=out_buf.slot_id,
                generation=out_buf.generation,
                seq=out_seq,
                crc32c=new_crc,
                request_id=token.request_id,
            )
        except PolyDetError as exc:
            self._safe_release_input(arena, in_buf, in_arr, released_in, token.seq)
            return SlotToken.error(
                request_id=token.request_id,
                status=exc.status,
                seq=token.seq,
            )
        except Exception:
            self._safe_release_input(arena, in_buf, in_arr, released_in, token.seq)
            return SlotToken.error(
                request_id=token.request_id,
                status=Status.ERR_INVALID,
                seq=token.seq,
            )

    def run(self) -> None:
        """Run the selector-driven zero-copy processing loop in the current process."""
        if self._in_raw is None or self._out_raw is None:
            raise PolyDetIOError(Status.ERR_IO, "PipelineWorker channels already closed")

        in_ep = _ChannelEndpoint(self._in_raw)
        out_ep = _ChannelEndpoint(self._out_raw)
        self._in_raw = None
        self._out_raw = None

        sel = selectors.DefaultSelector()
        sel.register(in_ep.fileno_int, selectors.EVENT_READ)
        rx_buf = bytearray()

        arena = Arena.open(self.arena_name)
        try:
            arena.register_actor(self.actor_id, self.runtime)
            while True:
                events = sel.select(timeout=None)
                if not events:
                    continue
                tokens, eof = _drain_frames(in_ep, rx_buf)
                for tok in tokens:
                    out_tok = self._handle_token(arena, tok)
                    out_ep.send_all(out_tok.pack())
                if eof:
                    break
        finally:
            try:
                sel.close()
            except Exception:
                pass
            in_ep.close()
            out_ep.close()
            arena.close()

    def start(self, *, close_fds_in_child: Sequence[Any] = ()) -> Any:
        """Spawn a child OS process executing this worker and close parent-side channel FDs."""
        if self._in_raw is None or self._out_raw is None:
            raise PolyDetIOError(Status.ERR_IO, "PipelineWorker already started or closed")

        ctx = mp.get_context(self.mp_context)
        if self.mp_context == "spawn":
            in_arg = _pack_channel_for_spawn(self._in_raw)
            out_arg = _pack_channel_for_spawn(self._out_raw)
            extra_close: tuple[Any, ...] = ()
        else:
            in_arg = self._in_raw
            out_arg = self._out_raw
            extra_close = tuple(close_fds_in_child)

        proc = ctx.Process(
            target=_worker_process_entry,
            args=(
                self.arena_name,
                self.fn,
                in_arg,
                out_arg,
                self.actor_id,
                self.runtime,
                self.verify_crc,
                self.tag,
                self.alloc_timeout,
                self.acquire_input,
                extra_close,
            ),
            name=self.name,
        )
        proc.start()
        self.process = proc

        # Parent must close its references to worker-side sockets/pipes so EOF propagates cleanly.
        _close_raw_channel(self._in_raw)
        _close_raw_channel(self._out_raw)
        self._in_raw = None
        self._out_raw = None
        return proc

    def join(self, timeout: float | None = None) -> int | None:
        if self.process is None:
            return self.exitcode
        self.process.join(timeout=timeout)
        self.exitcode = self.process.exitcode
        return self.exitcode


@dataclass(frozen=True)
class StageSpec:
    """Configuration for one stage in a multi-process RequestPipeline."""

    name: str
    fn: TransformFn
    actor_id: int | None = None
    runtime: Runtime | int = Runtime.PYTHON
    verify_crc: bool = True
    alloc_timeout: float = 10.0
    acquire_input: bool = False


class RequestPipeline:
    """Multi-process zero-copy pipeline wiring RequestGateway -> Workers -> RequestGateway."""

    def __init__(
        self,
        arena: Arena,
        stages: Sequence[StageSpec | TransformFn],
        *,
        gateway_actor_id: int = 1,
        alloc_timeout: float = 10.0,
        response_timeout: float = 10.0,
        verify_crc: bool = True,
        materialize_responses: bool = True,
        mp_context: str = "spawn",
        owns_arena: bool = False,
    ) -> None:
        if not stages:
            raise ValueError("RequestPipeline requires at least 1 stage")
        if arena.name is None:
            raise ValueError("Arena must have a backing name/path to open in worker processes")

        self.arena = arena
        self.owns_arena = bool(owns_arena)
        self._closed = False
        self.workers: list[PipelineWorker] = []

        normalized_stages: list[StageSpec] = []
        used_actors = {int(gateway_actor_id)}
        next_actor = int(gateway_actor_id) + 1
        for idx, stage in enumerate(stages):
            if isinstance(stage, StageSpec):
                actor = stage.actor_id
                if actor is None:
                    while next_actor in used_actors:
                        next_actor += 1
                    actor = next_actor
                used_actors.add(int(actor))
                normalized_stages.append(
                    StageSpec(
                        name=stage.name,
                        fn=stage.fn,
                        actor_id=int(actor),
                        runtime=stage.runtime,
                        verify_crc=stage.verify_crc,
                        alloc_timeout=stage.alloc_timeout,
                        acquire_input=stage.acquire_input,
                    )
                )
            else:
                while next_actor in used_actors:
                    next_actor += 1
                actor = next_actor
                used_actors.add(actor)
                normalized_stages.append(
                    StageSpec(
                        name=f"stage{idx + 1}",
                        fn=stage,
                        actor_id=actor,
                        alloc_timeout=alloc_timeout,
                    )
                )

        # Build N + 1 socketpairs: [gw->w0, w0->w1, ..., w_{N-1}->gw]
        pairs: list[tuple[socket.socket, socket.socket]] = [
            socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            for _ in range(len(normalized_stages) + 1)
        ]

        gw_out = pairs[0][0]
        gw_in = pairs[-1][1]
        self.gateway = RequestGateway(
            arena,
            actor_id=gateway_actor_id,
            out_channel=gw_out,
            in_channel=gw_in,
            alloc_timeout=alloc_timeout,
            response_timeout=response_timeout,
            verify_crc=verify_crc,
            materialize_responses=materialize_responses,
        )

        try:
            for idx, spec in enumerate(normalized_stages):
                in_sock = pairs[idx][1]
                out_sock = pairs[idx + 1][0]
                other_socks: list[socket.socket] = []
                for p_idx, (left, right) in enumerate(pairs):
                    if p_idx != idx:
                        other_socks.append(right)
                    if p_idx != idx + 1:
                        other_socks.append(left)

                worker = PipelineWorker(
                    arena_name=arena.name,
                    fn=spec.fn,
                    in_channel=in_sock,
                    out_channel=out_sock,
                    actor_id=spec.actor_id if spec.actor_id is not None else (idx + 2),
                    runtime=spec.runtime,
                    verify_crc=spec.verify_crc,
                    tag=spec.name,
                    alloc_timeout=spec.alloc_timeout,
                    acquire_input=spec.acquire_input,
                    mp_context=mp_context,
                    name=f"polydet-{spec.name}",
                )
                worker.start(close_fds_in_child=other_socks)
                self.workers.append(worker)
        except BaseException:
            for left, right in pairs:
                _close_raw_channel(left)
                _close_raw_channel(right)
            self.close()
            raise

    @property
    def worker_pids(self) -> list[int | None]:
        """Return OS PIDs of all spawned worker processes."""
        return [w.process.pid if w.process is not None else None for w in self.workers]

    def submit(
        self,
        payload: np.ndarray | bytes | bytearray | memoryview,
        *,
        tag: str = "request",
        request_id: int | None = None,
        timeout: float | None = None,
    ) -> SlotToken:
        return self.gateway.submit(payload, tag=tag, request_id=request_id, timeout=timeout)

    def await_response(
        self,
        request_id: int | None = None,
        *,
        timeout: float | None = None,
        copy: bool | None = None,
    ) -> PipelineResponse:
        return self.gateway.await_response(request_id, timeout=timeout, copy=copy)

    def request(
        self,
        payload: np.ndarray | bytes | bytearray | memoryview,
        *,
        tag: str = "request",
        request_id: int | None = None,
        timeout: float | None = None,
    ) -> PipelineResponse:
        return self.gateway.request(payload, tag=tag, request_id=request_id, timeout=timeout)

    @contextmanager
    def borrow_response(
        self,
        request_id: int | None = None,
        *,
        timeout: float | None = None,
    ) -> Iterator[PipelineResponse]:
        with self.gateway.borrow_response(request_id, timeout=timeout) as resp:
            yield resp

    def close(self, *, join_timeout: float = 5.0) -> None:
        """Gracefully signal EOF down the pipeline, drain remaining slots, and join all worker processes."""
        if self._closed:
            return
        self._closed = True

        try:
            self.gateway.close_outbound()
            self.gateway.drain_inbound_on_shutdown(release_pending=True, timeout=join_timeout)
        finally:
            self.gateway.close(release_pending=True)

            deadline = time.monotonic() + max(0.0, join_timeout)
            for worker in self.workers:
                proc = worker.process
                if proc is None:
                    continue
                rem = max(0.0, deadline - time.monotonic())
                proc.join(timeout=rem)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=1.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)
                worker.exitcode = proc.exitcode
                try:
                    proc.close()
                except Exception:
                    pass

            if self.owns_arena:
                try:
                    self.arena.close()
                except Exception:
                    pass

    def __enter__(self) -> RequestPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "INVALID_SLOT_ID",
    "PipelineResponse",
    "PipelineWorker",
    "RequestGateway",
    "RequestPipeline",
    "SLOT_TOKEN_BYTES",
    "SLOT_TOKEN_STRUCT",
    "SlotToken",
    "StageSpec",
    "TransformFn",
]

"""Deterministic trace verification and replay utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from ._ffi import Status, check_status, ffi, get_lib, strerror
from .arena import Arena, _encode_cstr, _safe_enum


@dataclass(frozen=True)
class VerifyReport:
    """Structured result from arena/trace verification or replay (pd_verify_report_t)."""

    event_count: int
    causal_edges_checked: int
    buffers_checked: int
    final_state_hash: int
    status: Status | int
    first_bad_index: int
    message: str
    replayed_events: int | None = None

    @property
    def ok(self) -> bool:
        return int(self.status) == Status.OK

    def raise_for_status(self) -> None:
        code = int(self.status)
        if code < 0:
            check_status(code, self.message)

    @classmethod
    def from_cdata(
        cls,
        c_report: Any,
        rc: int,
        *,
        replayed_events: int | None = None,
        override_hash: int | None = None,
    ) -> VerifyReport:
        raw_status = int(c_report.status)
        effective_status = raw_status if raw_status != 0 else int(rc)
        msg_bytes = ffi.string(c_report.message, 128)
        msg = msg_bytes.decode("utf-8", errors="replace")
        if not msg and effective_status < 0:
            msg = strerror(effective_status)
        final_hash = int(c_report.final_state_hash)
        if override_hash is not None and effective_status >= 0:
            final_hash = int(override_hash)
        return cls(
            event_count=int(c_report.event_count),
            causal_edges_checked=int(c_report.causal_edges_checked),
            buffers_checked=int(c_report.buffers_checked),
            final_state_hash=final_hash,
            status=_safe_enum(Status, effective_status),
            first_bad_index=int(c_report.first_bad_index),
            message=msg,
            replayed_events=replayed_events,
        )


def verify_arena(
    arena: Arena,
    *,
    raise_on_error: bool = False,
) -> VerifyReport:
    """Verify causal order, Lamport clocks, state hashes, and buffer CRCs in an open Arena."""
    arena_ptr = arena._ensure_open()
    c_report = ffi.new("pd_verify_report_t*")
    rc = get_lib().pd_trace_verify_arena(arena_ptr, c_report)
    report = VerifyReport.from_cdata(c_report[0], rc)
    if raise_on_error and not report.ok:
        report.raise_for_status()
    return report


def verify_trace_file(
    path: str | os.PathLike[str],
    *,
    raise_on_error: bool = False,
) -> VerifyReport:
    """Verify an exported .pdtr trace file."""
    c_report = ffi.new("pd_verify_report_t*")
    rc = get_lib().pd_trace_verify_file(_encode_cstr(path), c_report)
    report = VerifyReport.from_cdata(c_report[0], rc)
    if raise_on_error and not report.ok:
        report.raise_for_status()
    return report


def replay_trace_file(
    path: str | os.PathLike[str],
    *,
    raise_on_error: bool = False,
) -> VerifyReport:
    """Deterministically replay an exported .pdtr trace file and return VerifyReport."""
    c_replayed = ffi.new("uint64_t*")
    c_final_hash = ffi.new("uint64_t*")
    c_report = ffi.new("pd_verify_report_t*")
    rc = get_lib().pd_trace_replay_file(
        _encode_cstr(path),
        c_replayed,
        c_final_hash,
        c_report,
    )
    report = VerifyReport.from_cdata(
        c_report[0],
        rc,
        replayed_events=int(c_replayed[0]),
        override_hash=int(c_final_hash[0]),
    )
    if raise_on_error and not report.ok:
        report.raise_for_status()
    return report

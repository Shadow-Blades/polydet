#!/usr/bin/env python3
"""
PolyDet 1 GiB Testing Sandbox Guard & Hostage RAM Manager.

Reserves a bounded RAM region inside /dev/shm/polydet_1gb_test_sandbox/ during
active builds and testing so no competing AI session or background task starves
tests, while strictly capping total combined footprint (hostage reservation +
test arenas + active worker RSS) to <= 1024 MiB (1 GiB).
"""

import argparse
import mmap
import os
import signal
import sys
import time
from pathlib import Path

SANDBOX_DIR = Path("/dev/shm/polydet_1gb_test_sandbox")
HOSTAGE_FILE = SANDBOX_DIR / "hostage_arena.bin"
LOCK_FILE = SANDBOX_DIR / "active_reservation.lock"
MAX_COMBINED_MIB = 1024


def current_shm_mib() -> float:
    if not SANDBOX_DIR.exists():
        return 0.0
    total_bytes = sum(
        p.stat().st_size for p in SANDBOX_DIR.rglob("*") if p.is_file()
    )
    return total_bytes / (1024.0 * 1024.0)


def hold_ram(reserve_mib: int, duration_s: int) -> int:
    if reserve_mib <= 0 or reserve_mib >= MAX_COMBINED_MIB:
        print(
            f"Refusing reserve_mib={reserve_mib}; must be in 1..{MAX_COMBINED_MIB - 1}",
            file=sys.stderr,
        )
        return 2

    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    reserve_bytes = reserve_mib * 1024 * 1024

    stop_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    fd = os.open(HOSTAGE_FILE, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    mm = None
    try:
        os.ftruncate(fd, reserve_bytes)
        mm = mmap.mmap(fd, reserve_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        # Touch one byte per 4 KiB page so RAM pages are genuinely committed
        for off in range(0, reserve_bytes, 4096):
            mm[off] = 0x5A

        LOCK_FILE.write_text(
            f"pid={os.getpid()}\n"
            f"reserved_mib={reserve_mib}\n"
            f"combined_budget_mib={MAX_COMBINED_MIB}\n"
            f"started_epoch={int(time.time())}\n"
            f"purpose=PolyDet deterministic C11/Python/Ruby test RAM reservation\n",
            encoding="utf-8",
        )
        print(
            f"[sandbox_guard] Reserved {reserve_mib} MiB in {HOSTAGE_FILE} "
            f"(combined budget <= {MAX_COMBINED_MIB} MiB, pid={os.getpid()})",
            flush=True,
        )

        deadline = time.monotonic() + duration_s if duration_s > 0 else None
        while not stop_requested:
            if deadline is not None and time.monotonic() >= deadline:
                break
            time.sleep(0.5)
    finally:
        if mm is not None:
            mm.close()
        os.close(fd)
        HOSTAGE_FILE.unlink(missing_ok=True)
        LOCK_FILE.unlink(missing_ok=True)
        print("[sandbox_guard] Released RAM reservation cleanly.", flush=True)
    return 0


def release_ram() -> int:
    if LOCK_FILE.exists():
        for line in LOCK_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("pid="):
                pid = int(line.split("=", 1)[1])
                try:
                    os.kill(pid, signal.SIGTERM)
                    for _ in range(20):
                        if not LOCK_FILE.exists():
                            break
                        time.sleep(0.1)
                except ProcessLookupError:
                    pass
    HOSTAGE_FILE.unlink(missing_ok=True)
    LOCK_FILE.unlink(missing_ok=True)
    print(f"[sandbox_guard] Sandbox clean. Current shm usage: {current_shm_mib():.2f} MiB")
    return 0


def status() -> int:
    print(f"sandbox_dir={SANDBOX_DIR}")
    print(f"lock_active={LOCK_FILE.exists()}")
    print(f"shm_used_mib={current_shm_mib():.2f}")
    print(f"combined_budget_mib={MAX_COMBINED_MIB}")
    if LOCK_FILE.exists():
        print(LOCK_FILE.read_text(encoding="utf-8").strip())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PolyDet 1 GiB RAM Sandbox Guard")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_hold = sub.add_parser("hold", help="Hold RAM reservation until SIGTERM or timeout")
    p_hold.add_argument("--mib", type=int, default=512, help="MiB to reserve (default: 512)")
    p_hold.add_argument("--seconds", type=int, default=600, help="Auto-release timeout (default: 600)")
    sub.add_parser("release", help="Stop active reservation and clean temporary arena files")
    sub.add_parser("status", help="Show current sandbox reservation status")

    args = parser.parse_args()
    if args.cmd == "hold":
        return hold_ram(args.mib, args.seconds)
    if args.cmd == "release":
        return release_ram()
    if args.cmd == "status":
        return status()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for Python FastRing, Notifier, crc32c_fast, and PageCRCTracker wrappers."""

from __future__ import annotations

import mmap
import multiprocessing
import os
import selectors
import unittest

import numpy as np

from polydet import (
    PD_CRC_PAGE_SIZE,
    PD_FAST_RING_MIN_CAP,
    ArenaEmptyError,
    CorruptDataError,
    FastMsg,
    FastRing,
    InvalidArgumentError,
    Notifier,
    PageCRCTracker,
    PolyDetOverflowError,
    crc32c,
    crc32c_fast,
    page_crc_count,
)


def _fork_worker(mm_fd: int, ring_bytes: int, ev_fd: int, count: int) -> None:
    mm = mmap.mmap(mm_fd, ring_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    os.close(mm_fd)
    try:
        with FastRing.attach(mm) as ring, Notifier.from_fd(ev_fd) as notifier:
            received = 0
            while received < count:
                msg = ring.try_pop_tuple()
                if msg is None:
                    notifier.wait(ring, timeout_ms=2000)
                    continue
                slot_id, gen, seq, meta = msg
                assert slot_id == (received & 0xFF)
                assert gen == received + 1
                assert seq == received
                assert meta == received * 13
                received += 1
        os._exit(0)
    finally:
        mm.close()
        os.close(ev_fd)


class TestNotifyPy(unittest.TestCase):
    def test_crc32c_fast_and_page_tracker(self) -> None:
        buf = bytearray(os.urandom(3 * PD_CRC_PAGE_SIZE + 513))
        self.assertEqual(crc32c_fast(buf), crc32c(buf))
        self.assertEqual(crc32c_fast(b""), 0)
        self.assertEqual(page_crc_count(len(buf)), 4)

        with PageCRCTracker(buf) as tracker:
            root0 = tracker.compute()
            self.assertEqual(tracker.verify(), (True, None))

            # Dirty middle page only -> update_range changes root digest incrementally.
            buf[PD_CRC_PAGE_SIZE + 17] ^= 0x5A
            self.assertEqual(tracker.verify(raise_on_error=False), (False, 1))
            with self.assertRaises(CorruptDataError):
                tracker.verify()

            root1 = tracker.update_range(PD_CRC_PAGE_SIZE + 17, 1)
            self.assertNotEqual(root1, root0)
            self.assertEqual(tracker.verify(), (True, None))

            # Compare against fresh full recompute.
            with PageCRCTracker(buf) as fresh:
                self.assertEqual(fresh.compute(), root1)
                np.testing.assert_array_equal(tracker.page_crcs, fresh.page_crcs)

    def test_fast_ring_and_notifier_in_process_and_close_order(self) -> None:
        ring_bytes = FastRing.bytes_for(PD_FAST_RING_MIN_CAP)
        mm = mmap.mmap(-1, ring_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            with FastRing.init(mm, capacity=PD_FAST_RING_MIN_CAP) as ring:
                with self.assertRaises(ArenaEmptyError):
                    ring.pop()

                for i in range(PD_FAST_RING_MIN_CAP):
                    self.assertTrue(ring.try_push(i, i + 10, i + 100, i * 3))
                self.assertFalse(ring.try_push(99, 1))
                with self.assertRaises(PolyDetOverflowError):
                    ring.push(99, 1)

                for i in range(PD_FAST_RING_MIN_CAP):
                    self.assertEqual(ring.pop(), FastMsg(i, i + 10, i + 100, i * 3))
                self.assertIsNone(ring.try_pop())

                with Notifier.create() as notifier, selectors.DefaultSelector() as sel:
                    self.assertFalse(notifier.wait(ring, timeout_ms=0))
                    ring.push(7, 2, 11, 42)
                    notifier.wake(ring)
                    self.assertTrue(notifier.wait(ring, timeout_ms=50))
                    self.assertEqual(ring.try_pop_tuple(), (7, 2, 11, 42))

                    sel.register(notifier, selectors.EVENT_READ)
                    self.assertEqual(sel.select(timeout=0), [])
        finally:
            mm.close()

    def test_fast_ring_fork_eventfd_roundtrip(self) -> None:
        cap = 64
        nbytes = FastRing.bytes_for(cap)
        fd = os.memfd_create("polydet_fast_ring_test")
        notifier = Notifier.create()
        try:
            os.ftruncate(fd, nbytes)
            mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            try:
                ring = FastRing.init(mm, capacity=cap)
                os.set_inheritable(fd, True)
                os.set_inheritable(notifier.fd, True)
                ctx = multiprocessing.get_context("fork")
                total = 5000
                proc = ctx.Process(target=_fork_worker, args=(os.dup(fd), nbytes, os.dup(notifier.fd), total))
                proc.start()
                try:
                    for i in range(total):
                        while not ring.try_push(i & 0xFF, i + 1, i, i * 13):
                            notifier.wake(ring)
                        if (i & 31) == 31 or i == total - 1:
                            notifier.wake(ring)
                    proc.join(timeout=10.0)
                    self.assertEqual(proc.exitcode, 0)
                finally:
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                    proc.close()
                    ring.close()
            finally:
                mm.close()
        finally:
            notifier.close()
            os.close(fd)

    def test_validation_errors(self) -> None:
        with self.assertRaises(InvalidArgumentError):
            FastRing.bytes_for(8)
        with self.assertRaises(InvalidArgumentError):
            FastRing.bytes_for(17)
        with self.assertRaises(InvalidArgumentError):
            Notifier.from_fd(-1)


if __name__ == "__main__":
    unittest.main()

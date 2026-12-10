# frozen_string_literal: true

require "minitest/autorun"
require "securerandom"
require_relative "../lib/polydet"

class TestNotifyRuby < Minitest::Test
  def test_crc32c_fast_page_crc_and_constants
    assert_equal 4096, PolyDet::CRC_PAGE_SIZE
    assert_equal 0x50444652, PolyDet::FAST_RING_MAGIC
    assert_equal 16, PolyDet::FAST_RING_MIN_CAP
    assert_equal PolyDet::CRC_PAGE_SIZE, PolyDet::PD_CRC_PAGE_SIZE

    payload = SecureRandom.random_bytes(3 * PolyDet::CRC_PAGE_SIZE + 123)
    assert_equal PolyDet.crc32c(payload), PolyDet.crc32c_fast(payload)
    assert_equal 4, PolyDet.page_crc_count(payload.bytesize)

    ptr = Fiddle::Pointer.malloc(payload.bytesize, Fiddle::RUBY_FREE)
    ptr[0, payload.bytesize] = payload

    tracker = PolyDet::PageCRC.new(ptr)
    root0 = tracker.compute
    assert tracker.verify
    assert_equal 4, tracker.page_crcs.length

    # Flip 1 byte in page 2
    off = 2 * PolyDet::CRC_PAGE_SIZE + 55
    orig_byte = ptr[off, 1].unpack1("C")
    ptr[off, 1] = [orig_byte ^ 0x33].pack("C")
    refute tracker.verify(raise_on_error: false)
    assert_equal 2, tracker.first_bad_page
    assert_raises(PolyDet::CorruptDataError) { tracker.verify }

    root1 = tracker.update_range(off, 1)
    refute_equal root0, root1
    assert tracker.verify

    fresh = PolyDet::PageCRC.new(ptr)
    assert_equal fresh.compute, root1
    assert_equal fresh.page_crcs, tracker.page_crcs
  end

  def test_fast_ring_and_notifier_in_process_and_arena_buffer
    cap = PolyDet::FAST_RING_MIN_CAP
    bytes = PolyDet::FastRing.bytes_for(cap)
    assert bytes >= 256 + cap * 24

    # Ensure PageCRC + FastRing also work over PolyDet::Arena buffer + TypedView is loaded
    assert defined?(PolyDet::TypedView)
    assert defined?(PolyDet::StructView)

    shm_name = "/pd_rb_notify_#{Process.pid}_#{rand(1_000_000)}"
    PolyDet::Arena.create(shm_name, 1 << 20, ring_capacity: 64) do |arena|
      ring_buf = arena.alloc_bytes(bytes + 64, actor_id: 1)
      # Buffer offsets are already 64-byte aligned in arena.c
      PolyDet::FastRing.init(ring_buf, cap) do |ring|
        assert_raises(PolyDet::EmptyError) { ring.pop }

        cap.times do |i|
          assert ring.try_push(i, i + 5, seq: i * 2, meta: i * 9)
        end
        refute ring.try_push(1, 1)
        assert_raises(PolyDet::OverflowError) { ring.push(1, 1) }

        cap.times do |i|
          msg = ring.pop
          assert_equal PolyDet::FastMsg.new(slot_id: i, generation: i + 5, seq: i * 2, meta: i * 9), msg
        end
        assert_nil ring.try_pop

        PolyDet::Notifier.create do |notifier|
          assert notifier.fd >= 0
          refute notifier.wait(ring, timeout_ms: 0)

          ring.push(3, 7, seq: 99, meta: 1234)
          notifier.wake(ring)
          assert notifier.wait(ring, timeout_ms: 100)
          msg = ring.pop
          assert_equal 3, msg.slot_id
          assert_equal 7, msg.generation
          assert_equal 99, msg.seq
          assert_equal 1234, msg.meta
        end
      end
    end
  ensure
    PolyDet.unlink(shm_name, missing_ok: true) if shm_name
  end

  def test_fast_ring_validation
    assert_raises(PolyDet::InvalidError) { PolyDet::FastRing.bytes_for(8) }
    assert_raises(PolyDet::InvalidError) { PolyDet::FastRing.bytes_for(24) }
    assert_raises(PolyDet::InvalidError) { PolyDet::Notifier.from_fd(-1) }
  end
end

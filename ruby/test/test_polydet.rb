# frozen_string_literal: true

require "fileutils"
require "minitest/autorun"
require "polydet"
require "tmpdir"

class TestPolyDet < Minitest::Test
  TEST_ARENA_BYTES = 4 * 1024 * 1024 # 4 MiB (strictly <= 16 MiB sandbox budget)
  TEST_RING_CAP = 64

  def setup
    @sandbox_dir = create_sandbox_dir
    @counter = 0
    @arenas = []
    @arena_paths = []
    @trace_paths = []
  end

  def teardown
    @arenas.each do |arena|
      arena.close unless arena.closed?
    rescue PolyDet::Error
      nil
    end
    @arena_paths.each do |path|
      PolyDet.unlink(path, missing_ok: true) if PolyDet.loaded?
      File.delete(path) if File.exist?(path)
    end
    @trace_paths.each do |path|
      File.delete(path) if File.exist?(path)
    end
    FileUtils.rm_rf(@sandbox_dir) if @sandbox_dir && Dir.exist?(@sandbox_dir)
  end

  def create_sandbox_dir
    if File.directory?("/dev/shm") && File.writable?("/dev/shm")
      Dir.mktmpdir("polydet_ruby_test_", "/dev/shm")
    else
      Dir.mktmpdir("polydet_ruby_test_")
    end
  rescue SystemCallError
    Dir.mktmpdir("polydet_ruby_test_")
  end

  def unique_arena_path(label)
    @counter += 1
    path = File.join(@sandbox_dir, "ruby_test_#{Process.pid}_#{object_id}_#{@counter}_#{label}.arena")
    @arena_paths << path
    PolyDet.unlink(path, missing_ok: true)
    path
  end

  def unique_trace_path(label)
    @counter += 1
    path = File.join(@sandbox_dir, "ruby_test_#{Process.pid}_#{object_id}_#{@counter}_#{label}.pdtr")
    @trace_paths << path
    File.delete(path) if File.exist?(path)
    path
  end

  def create_arena(label, bytes: TEST_ARENA_BYTES, ring_capacity: TEST_RING_CAP, seed: 42)
    path = unique_arena_path(label)
    arena = PolyDet::Arena.create(path, bytes, ring_capacity: ring_capacity, seed: seed)
    @arenas << arena
    [arena, path]
  end

  def drain_events(arena, actor_id, cursor, runtime: PolyDet::Runtime::RUBY)
    events = []
    loop do
      ev = arena.try_consume_next(actor_id, cursor, runtime: runtime)
      break if ev.nil?

      events << ev
    end
    events
  end

  def test_arena_create_open_stats_and_unlink
    arena, path = create_arena("lifecycle", seed: 0x1234_5678_9abc_def0)
    assert File.exist?(path)
    refute arena.closed?

    assert arena.register_actor(1, runtime: :ruby)
    assert arena.register_actor(2, runtime: :python)

    stats = arena.stats
    assert_instance_of PolyDet::Stats, stats
    assert_operator stats.arena_bytes, :>=, TEST_ARENA_BYTES
    assert_operator stats.data_capacity, :>, 0
    assert_operator stats.free_bytes, :>, 0
    assert_operator stats.ring_capacity, :>=, TEST_RING_CAP
    assert_equal 0x1234_5678_9abc_def0, stats.seed
    assert arena.verify_heap

    PolyDet::Arena.open(path) do |reopened|
      assert_equal stats.seed, reopened.stats.seed
      assert_equal stats.arena_bytes, reopened.stats.arena_bytes
      assert reopened.verify_heap
    end

    arena.close
    assert arena.closed?
    arena.close # idempotent

    assert_raises(PolyDet::Error) { arena.stats }

    assert PolyDet.unlink(path)
    refute File.exist?(path)
    refute PolyDet.unlink(path, missing_ok: true)
    assert_raises(PolyDet::NotFoundError) { PolyDet::Arena.open(path) }
  end

  def test_zero_copy_buffer_read_write_and_shared_mapping
    arena, path = create_arena("zerocopy")
    arena.register_actor(1, runtime: :ruby)
    arena.register_actor(2, runtime: :c)

    buf = arena.alloc_bytes(256, actor_id: 1)
    assert_instance_of PolyDet::Buffer, buf
    assert_equal 256, buf.size
    assert_equal PolyDet::DType::BYTES, buf.dtype

    payload = "PolyDet-Ruby-\x00\x01\xfe\xff".b
    written = buf.write_bytes(payload, 32)
    assert_equal payload.bytesize, written
    assert_equal payload, buf.read_bytes(32, payload.bytesize)

    ptr = buf.pointer
    assert_instance_of Fiddle::Pointer, ptr
    assert_equal 256, ptr.size

    # Mutate directly through Fiddle::Pointer and verify zero-copy visibility across handles.
    ptr[0, 8] = "DIRECTMM"
    assert_equal "DIRECTMM", buf.read_bytes(0, 8)

    PolyDet::Arena.open(path) do |peer|
      peer_buf = peer.buffer(buf.slot_id, buf.generation, actor_id: 2, runtime: :c)
      assert_equal "DIRECTMM", peer_buf.read_bytes(0, 8)
      assert_equal payload, peer_buf.read_bytes(32, payload.bytesize)

      peer_buf.pointer[8, 4] = "PEER"
      assert_equal "PEER", buf.read_bytes(8, 4)
    end

    assert_raises(RangeError) { buf.read_bytes(-1, 4) }
    assert_raises(RangeError) { buf.read_bytes(250, 10) }
    assert_raises(RangeError) { buf.write_bytes("too_long", 252) }
  end

  def test_float64_and_int64_packed_array_helpers
    arena, = create_arena("numeric")
    arena.register_actor(1, runtime: :ruby)

    fbuf = arena.alloc_float64(6, actor_id: 1)
    assert_equal PolyDet::DType::FLOAT64, fbuf.dtype
    assert_equal [6], fbuf.shape
    assert_equal 48, fbuf.size

    floats = [-42.5, 0.0, 1.25, Math::PI, -1.0e12, 987_654.321]
    assert_equal 6, fbuf.write_float64_array(floats)
    assert_equal floats, fbuf.read_float64_array

    fbuf.write_float64(1, -99.875)
    assert_equal(-99.875, fbuf.read_float64(1))
    assert_equal [1.25, Math::PI], fbuf.read_float64_array(offset: 16, count: 2)

    ibuf = arena.alloc_int64([2, 3], actor_id: 1)
    assert_equal PolyDet::DType::INT64, ibuf.dtype
    assert_equal [2, 3], ibuf.shape
    assert_equal 48, ibuf.size

    ints = [-(1 << 62), -7, 0, 7, 123_456_789_012_345, (1 << 62) - 1]
    assert_equal 6, ibuf.write_int64_array(ints)
    assert_equal ints, ibuf.read_int64_array

    ibuf.write_int64(2, -123_456)
    assert_equal(-123_456, ibuf.read_int64(2))
    assert_equal [7, 123_456_789_012_345], ibuf.read_int64_array(offset: 24, count: 2)

    # Also exercise int32, float32, and uint8 packed helpers.
    i32_buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :int32, shape: [4])
    i32_vals = [-2_000_000_000, -1, 0, 2_000_000_000]
    i32_buf.write_int32_array(i32_vals)
    assert_equal i32_vals, i32_buf.read_int32_array

    f32_buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :float32, shape: [3])
    f32_vals = [-1.5, 0.0, 2.25]
    f32_buf.write_float32_array(f32_vals)
    assert_equal f32_vals, f32_buf.read_float32_array

    u8_buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :uint8, shape: [4])
    u8_vals = [0, 1, 128, 255]
    u8_buf.write_uint8_array(u8_vals)
    assert_equal u8_vals, u8_buf.read_uint8_array
  end

  def test_publish_consume_causal_chain_and_empty_error
    arena, = create_arena("causal")
    arena.register_actor(1, runtime: :ruby)
    arena.register_actor(2, runtime: :ruby)

    cursor = PolyDet::Cursor.new(0)
    drain_events(arena, 2, cursor)
    assert_raises(PolyDet::EmptyError) { arena.consume_next(2, cursor) }

    buf1 = arena.alloc_float64(4, actor_id: 1)
    buf1.write_float64_array([1.0, 2.0, 3.0, 4.0])
    r1 = arena.publish(buf1, actor_id: 1, tag: "stage_1", meta: [11, 22])
    assert_instance_of PolyDet::PublishReceipt, r1
    assert_operator r1.seq, :>=, 1
    assert_operator r1.lamport_ts, :>=, 1

    drained1 = drain_events(arena, 2, cursor)
    ev1 = drained1.find { |e| e.op == PolyDet::Op::BUF_PUBLISH && e.slot_id == buf1.slot_id }
    refute_nil ev1
    assert_equal r1.seq, ev1.seq
    assert_equal r1.lamport_ts, ev1.lamport_ts
    assert_equal 1, ev1.actor_id
    assert_equal PolyDet::Runtime::RUBY, ev1.runtime
    assert_equal buf1.generation, ev1.generation
    assert_equal "stage_1", ev1.tag
    assert_equal [11, 22], ev1.meta
    assert_equal buf1.size, ev1.payload_bytes
    assert_equal buf1.compute_crc32c, ev1.payload_crc32c

    # Consumer acquires buf1 zero-copy, transforms values into buf2, and links causally to ev1.
    cbuf1 = arena.acquire(ev1.slot_id, ev1.generation)
    transformed = cbuf1.read_float64_array.map { |x| x * 10.0 }
    buf2 = arena.alloc_float64(4, actor_id: 2)
    buf2.write_float64_array(transformed)
    r2 = buf2.publish(actor_id: 2, prev_causal_seq: ev1, tag: "stage_2", meta: [33, 44])

    drained2 = drain_events(arena, 2, cursor)
    ev2 = drained2.find { |e| e.op == PolyDet::Op::BUF_PUBLISH && e.slot_id == buf2.slot_id }
    refute_nil ev2
    assert_equal r2.seq, ev2.seq
    assert_equal ev1.seq, ev2.prev_causal_seq
    assert_operator ev2.lamport_ts, :>, ev1.lamport_ts
    assert_equal "stage_2", ev2.tag
    assert_equal [33, 44], ev2.meta
    assert_equal [10.0, 20.0, 30.0, 40.0], buf2.read_float64_array

    rel_seq = cbuf1.release(actor_id: 2, prev_causal_seq: ev2.seq)
    assert_operator rel_seq, :>, ev2.seq

    # Invalid future causal dependency must raise CausalError.
    assert_raises(PolyDet::CausalError) do
      arena.log_event(actor_id: 1, prev_causal_seq: 999_999, tag: "bad_edge")
    end
  end

  def test_stale_generation_error
    arena, = create_arena("stale_gen")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_bytes(128, actor_id: 1)
    slot_id = buf.slot_id
    gen = buf.generation

    # Wrong generation on an active slot must raise StaleGenerationError.
    assert_raises(PolyDet::StaleGenerationError) { arena.acquire(slot_id, gen + 1) }
    assert_raises(PolyDet::StaleGenerationError) { arena.publish(slot_id, gen + 1, actor_id: 1) }
    assert_raises(PolyDet::StaleGenerationError) { arena.verify_crc(slot_id, gen + 1, 0) }
    assert_raises(PolyDet::StaleGenerationError) { arena.release(slot_id, gen + 1, actor_id: 1) }

    # Release buffer and allocate a replacement; old handle must raise StaleGenerationError.
    buf.release(actor_id: 1)
    replacement = arena.alloc_bytes(128, actor_id: 1)
    assert_operator replacement.size, :==, 128

    assert_raises(PolyDet::StaleGenerationError) { buf.read_bytes(0, 8) }
    assert_raises(PolyDet::StaleGenerationError) { buf.write_bytes("stale", 0) }
    assert_raises(PolyDet::StaleGenerationError) { buf.acquire }
    assert_raises(PolyDet::StaleGenerationError) { buf.publish }
    assert_raises(PolyDet::StaleGenerationError) { buf.verify_crc }
  end

  def test_crc32c_tamper_raises_corrupt_data_error
    arena, = create_arena("crc_tamper")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_bytes(64, actor_id: 1)
    data = ("deterministic_payload_v1".b + ("\x00".b * 40))
    buf.write_bytes(data, 0)

    expected_crc = PolyDet.crc32c(data)
    assert_equal expected_crc, buf.compute_crc32c

    buf.publish(actor_id: 1, tag: "crc_ok")
    assert buf.verify_crc
    assert arena.verify_crc(buf.slot_id, buf.generation, expected_crc)

    # Silently flip one byte directly in shared memory to simulate corruption.
    ptr = buf.pointer
    orig_byte = ptr[0, 1].unpack1("C")
    ptr[0, 1] = [orig_byte ^ 0xFF].pack("C")

    assert_raises(PolyDet::CorruptDataError) { buf.verify_crc }
    assert_raises(PolyDet::CorruptDataError) { arena.verify_arena }
  end

  def test_trace_export_verify_replay_and_determinism
    hashes = []
    trace_path = unique_trace_path("valid")

    2.times do |run_idx|
      arena, = create_arena("replay_#{run_idx}", seed: 777)
      arena.register_actor(1, runtime: :ruby)
      arena.register_actor(2, runtime: :python)

      prng = PolyDet::Prng.new(999)
      vals = Array.new(8) { prng.next_u64 & 0x7FFF_FFFF }

      b1 = arena.alloc_int64(8, actor_id: 1)
      b1.write_int64_array(vals)
      r1 = b1.publish(actor_id: 1, tag: "gen_vec", meta: [1, 8])

      b2 = arena.alloc_float64(4, actor_id: 2, runtime: :python)
      b2.write_float64_array([1.0, 2.0, 3.0, 4.0])
      r2 = b2.publish(actor_id: 2, runtime: :python, prev_causal_seq: r1.seq, tag: "scale_vec", meta: [2, 4])

      arena.log_event(
        actor_id: 1,
        runtime: :ruby,
        op: :checkpoint,
        prev_causal_seq: r2.seq,
        tag: "chkpt",
        meta: [42, 84]
      )

      report = arena.verify_arena
      assert report.ok?
      assert_operator report.event_count, :>=, 3
      assert_operator report.causal_edges_checked, :>=, 2
      assert_operator report.buffers_checked, :>=, 2
      hashes << report.final_state_hash

      next unless run_idx == 0

      exported = arena.export_trace(trace_path)
      assert_equal trace_path, exported
      assert File.exist?(trace_path)

      file_report = PolyDet.verify_trace_file(trace_path)
      assert file_report.ok?
      assert_equal report.event_count, file_report.event_count
      assert_equal report.final_state_hash, file_report.final_state_hash

      replayer = PolyDet::Replayer.new(trace_path)
      assert_equal file_report, replayer.verify

      replay_res = PolyDet.replay_trace_file(trace_path)
      assert replay_res.ok?
      assert_equal report.event_count, replay_res.replayed_events
      assert_equal report.final_state_hash, replay_res.final_state_hash
      assert_equal replay_res, replayer.replay
    end

    assert_equal hashes[0], hashes[1], "Identical deterministic runs must produce identical state hashes"

    # Corrupt exported trace file and ensure verification rejects it.
    bad_trace = unique_trace_path("tampered")
    raw = File.binread(trace_path)
    mid = raw.bytesize / 2
    raw.setbyte(mid, raw.getbyte(mid) ^ 0xFF)
    File.binwrite(bad_trace, raw)

    assert_raises(PolyDet::Error) { PolyDet.verify_trace_file(bad_trace) }
    bad_report = PolyDet.verify_trace_file(bad_trace, raise_on_error: false)
    refute bad_report.ok?
  end

  def test_nomem_error_and_utilities
    arena, = create_arena("nomem", bytes: 1024 * 1024)
    arena.register_actor(1, runtime: :ruby)

    assert_raises(PolyDet::NoMemError) do
      64.times { arena.alloc_bytes(64 * 1024, actor_id: 1) }
    end

    assert_equal 0, PolyDet.crc32c("")
    assert_equal 0xE3069283, PolyDet.crc32c("123456789")

    v1, s1 = PolyDet.prng_next(12345)
    v2, _s2 = PolyDet.prng_next(s1)
    prng = PolyDet::Prng.new(12345)
    assert_equal v1, prng.next_u64
    assert_equal v2, prng.next_u64
    assert_kind_of String, PolyDet.strerror(PolyDet::Status::OK)
  end

  def test_abi_constants_structs_and_exception_hierarchy
    assert_equal 0x50444554, PolyDet::MAGIC
    assert_equal 0x50445452, PolyDet::TRACE_MAGIC
    assert_equal 1, PolyDet::ABI_VERSION
    assert_equal 4, PolyDet::MAX_DIMS
    assert_equal 32, PolyDet::TAG_LEN
    assert_equal 64, PolyDet::MAX_ACTORS
    assert_equal 4096, PolyDet::MAX_SLOTS
    assert_equal 64, PolyDet::MIN_RING_CAP

    assert_equal 112, PolyDet::Native::BufDescStruct.size
    assert_equal 128, PolyDet::Native::EventStruct.size
    assert_equal 80, PolyDet::Native::StatsStruct.size
    assert_equal 168, PolyDet::Native::VerifyReportStruct.size

    assert_operator PolyDet::StaleGenerationError, :<, PolyDet::Error
    assert_operator PolyDet::CorruptDataError, :<, PolyDet::Error
    assert_operator PolyDet::CausalError, :<, PolyDet::Error
    assert_operator PolyDet::EmptyError, :<, PolyDet::Error
    assert_operator PolyDet::NoMemError, :<, PolyDet::Error

    assert_equal PolyDet::DType::FLOAT64, PolyDet::DType.resolve(:float64)
    assert_equal 8, PolyDet::DType.byte_size(:float64)
    assert_equal PolyDet::Runtime::RUBY, PolyDet::Runtime.resolve(:ruby)
    assert_equal PolyDet::Op::CHECKPOINT, PolyDet::Op.resolve(:checkpoint)
  end

  def test_refcount_internal_cursor_read_event_and_block_create
    block_path = unique_arena_path("block_create")
    PolyDet::Arena.create(block_path, TEST_ARENA_BYTES, ring_capacity: TEST_RING_CAP, seed: 314) do |arena|
      arena.register_actor(1, runtime: :ruby)
      arena.register_actor(2, runtime: :go)

      buf = arena.alloc_bytes(64, actor_id: 1)
      initial_ref = buf.info.refcount
      assert_operator initial_ref, :>=, 1

      buf.write_bytes("refcount_payload", 0)
      receipt = buf.publish(actor_id: 1, tag: "ref_pub", meta: [7, 9])
      assert_equal [receipt.seq, receipt.lamport_ts], receipt.to_a

      # Consume with Arena's internal per-actor cursor (cursor = nil).
      seen = []
      loop do
        ev = arena.consume_next(2)
        seen << ev
        break if ev.seq == receipt.seq
      rescue PolyDet::EmptyError
        flunk "Expected event seq=#{receipt.seq} before EmptyError"
      end
      pub_ev = seen.last
      assert_equal :ruby, pub_ev.runtime_name
      assert_equal :buf_publish, pub_ev.op_name
      assert_equal "ref_pub", pub_ev.to_h[:tag]

      assert_operator arena.event_count, :>=, receipt.seq
      re_read = arena.read_event(receipt.seq)
      assert_equal pub_ev, re_read

      # Acquire increments refcount; release decrements it cleanly back to zero-free.
      acquired = arena.acquire(buf.slot_id, buf.generation)
      assert_equal initial_ref + 1, acquired.info.refcount
      assert_equal initial_ref + 1, buf.refresh!.refcount

      acquired.release(actor_id: 2, runtime: :go, prev_causal_seq: receipt)
      assert_equal initial_ref, buf.info.refcount
      buf.release(actor_id: 1)
      assert_raises(PolyDet::StaleGenerationError) { buf.refresh! }
    end

    # Re-open after block exited to verify arena.close ran automatically.
    PolyDet::Arena.open(block_path) do |reopened|
      assert_equal 314, reopened.stats.seed
    end
  end

  def test_zero_dim_scalar_zero_byte_shape_negative_strides_and_overflow
    arena, = create_arena("shape_validation")
    arena.register_actor(1, runtime: :ruby)

    scalar = arena.alloc_buffer(nil, actor_id: 1, dtype: :float64, shape: [])
    assert_equal PolyDet::DType::FLOAT64, scalar.dtype
    assert_equal [], scalar.shape
    assert_equal [], scalar.strides
    assert_equal 8, scalar.size
    assert_equal 0, scalar.info.ndim

    scalar.write_float64(0, Math::PI)
    assert_equal Math::PI, scalar.read_float64(0)
    scalar.publish(actor_id: 1, tag: "scalar_0d")
    assert scalar.verify_crc

    scalar_convenience = arena.alloc_float64([], actor_id: 1)
    assert_equal [], scalar_convenience.shape
    assert_equal 8, scalar_convenience.size

    err = assert_raises(PolyDet::InvalidError) do
      arena.alloc_buffer(nil, actor_id: 1, dtype: :float64, shape: [0, 4])
    end
    assert_equal PolyDet::Status::ERR_INVALID, err.status

    assert_raises(ArgumentError) do
      arena.alloc_buffer(nil, actor_id: 1, dtype: :float64, shape: [2, 2], strides: [16, -8])
    end

    assert_raises(ArgumentError) do
      arena.alloc_buffer(nil, actor_id: 1, dtype: :float64, shape: [1 << 62, 1 << 62])
    end

    assert_raises(ArgumentError) do
      arena.alloc_buffer(nil, actor_id: 1, dtype: :uint8, shape: [1 << 63])
    end
  end

  def test_verify_crc_on_unpublished_buffer_and_embedded_nul_crc32c
    arena, = create_arena("verify_crc_unpublished")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_bytes(7, actor_id: 1)
    payload = "abc\x00def".b
    buf.write_bytes(payload, 0)

    err = assert_raises(PolyDet::InvalidError) { buf.verify_crc }
    assert_equal PolyDet::Status::ERR_INVALID, err.status

    crc = PolyDet.crc32c("abc\x00def")
    assert_kind_of Integer, crc
    refute_equal PolyDet.crc32c("abc"), crc
    refute_equal PolyDet.crc32c("abc\x00xyz"), crc
    assert_equal crc, buf.compute_crc32c
    assert buf.verify_crc(crc)

    buf.publish(actor_id: 1, tag: "nul_bytes")
    assert buf.verify_crc

    buf.release(actor_id: 1)
    assert_raises(PolyDet::StaleGenerationError) { buf.verify_crc }
  end

  def test_reset_cursor_thread_safe_cursors_and_log_event_validation
    arena, = create_arena("cursor_log_event")
    arena.register_actor(1, runtime: :ruby)
    arena.register_actor(2, runtime: :ruby)

    r1 = arena.log_event(actor_id: 1, op: :checkpoint, tag: "chkpt_1", meta: [1, 2])
    r2 = arena.log_event(actor_id: 1, op: :custom, prev_causal_seq: r1.seq, tag: "custom_2", meta: [3, 4])

    ev1 = arena.read_event(r1.seq)
    assert_equal 0xFFFF_FFFF, ev1.slot_id
    assert_equal 0, ev1.generation

    explicit_zero = arena.log_event(actor_id: 1, op: :custom, slot_id: 0, generation: 0, tag: "slot0")
    assert_equal 0, arena.read_event(explicit_zero.seq).slot_id

    buf = arena.alloc_bytes(32, actor_id: 1)
    assert_raises(PolyDet::Error) do
      arena.log_event(
        actor_id: 1,
        op: PolyDet::Op::BUF_RELEASE,
        slot_id: buf.slot_id,
        generation: buf.generation
      )
    end

    consumed = []
    while (ev = arena.try_consume_next(2))
      consumed << ev
    end
    refute_empty consumed
    assert_raises(PolyDet::EmptyError) { arena.consume_next(2) }

    assert_equal 0, arena.reset_cursor(2)
    reconsumed = []
    while (ev = arena.try_consume_next(2))
      reconsumed << ev
    end
    assert_equal consumed.map(&:seq), reconsumed.map(&:seq)

    arena.reset_cursor(2, r2.seq)
    partial = []
    while (ev = arena.try_consume_next(2))
      partial << ev
    end
    assert_equal reconsumed.select { |e| e.seq > r2.seq }.map(&:seq), partial.map(&:seq)

    # Verify internal cursor updates are thread-safe under concurrent consumption.
    arena.reset_cursor(2, 0)
    per_thread = [[], []]
    threads = per_thread.map do |bucket|
      Thread.new do
        while (ev = arena.try_consume_next(2))
          bucket << ev.seq
        end
      end
    end
    threads.each(&:join)
    combined = per_thread.flatten.sort
    assert_equal consumed.map(&:seq), combined
  end

  def test_fiddle_pointer_safe_after_arena_close_and_gc
    arena, = create_arena("ptr_lifetime")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_bytes(64, actor_id: 1)
    buf.write_bytes("ALIVE_AFTER_CLOSE", 0)
    ptr = buf.pointer

    arena.close
    assert arena.closed?
    assert_raises(PolyDet::Error) { arena.stats }
    assert_raises(PolyDet::Error) { arena.reset_cursor(1, 0) }
    assert_raises(PolyDet::Error) { buf.read_bytes(0, 17) }
    assert_raises(PolyDet::Error) { buf.pointer }

    GC.start
    assert_equal "ALIVE_AFTER_CLOSE", ptr[0, 17]
    ptr[0, 5] = "STILL"
    assert_equal "STILL_AFTER_CLOSE", ptr[0, 17]

    ephemeral_ptr = allocate_ephemeral_pointer(unique_arena_path("ptr_gc_arena"))
    GC.start
    assert_equal "EPHEMERAL_ALIVE", ephemeral_ptr[0, 15]
    ephemeral_ptr[0, 9] = "STILL_MAP"
    assert_equal "STILL_MAP_ALIVE", ephemeral_ptr[0, 15]
  end

  private

  def allocate_ephemeral_pointer(path)
    arena = PolyDet::Arena.create(path, TEST_ARENA_BYTES, ring_capacity: TEST_RING_CAP, seed: 55)
    arena.register_actor(1, runtime: :ruby)
    buf = arena.alloc_bytes(64, actor_id: 1)
    buf.write_bytes("EPHEMERAL_ALIVE", 0)
    buf.pointer
  end
end

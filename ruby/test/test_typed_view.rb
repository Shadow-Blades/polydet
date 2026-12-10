# frozen_string_literal: true

require "fileutils"
require "minitest/autorun"
require "polydet/typed_view"
require "tmpdir"

class TestTypedView < Minitest::Test
  TEST_ARENA_BYTES = 4 * 1024 * 1024 # 4 MiB (strictly <= 16 MiB sandbox budget)
  TEST_RING_CAP = 64

  def setup
    @sandbox_dir = create_sandbox_dir
    @counter = 0
    @arenas = []
    @arena_paths = []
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
    FileUtils.rm_rf(@sandbox_dir) if @sandbox_dir && Dir.exist?(@sandbox_dir)
  end

  def test_all_dtypes_read_write_and_bytes_as_uint8
    arena, = create_arena("dtypes")
    arena.register_actor(1, runtime: :ruby)

    # :bytes treated as :uint8
    bytes_buf = arena.alloc_bytes(6, actor_id: 1)
    bytes_view = PolyDet::TypedView.new(bytes_buf)
    assert_equal :uint8, bytes_view.dtype
    assert_equal 1, bytes_view.elem_size
    assert_equal "C", bytes_view.pack_format
    assert_equal [6], bytes_view.shape
    assert_equal [1], bytes_view.strides
    assert_equal 6, bytes_view.length

    "AB\x00\x7f\x80\xff".b.bytes.each_with_index { |b, i| bytes_view[i] = b }
    assert_equal "AB\x00\x7f\x80\xff".b, bytes_buf.read_bytes(0, 6)
    bytes_buf.write_bytes("Z", 0)
    assert_equal "Z".ord, bytes_view[0]

    # :uint8
    u8_buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :uint8, shape: [4])
    u8_view = PolyDet::TypedView.new(u8_buf)
    assert_equal :uint8, u8_view.dtype
    [0, 1, 128, 255].each_with_index { |v, i| u8_view[i] = v }
    assert_equal [0, 1, 128, 255], u8_view.to_a
    assert_equal [0, 1, 128, 255], u8_buf.read_uint8_array
    assert_raises(RangeError) { u8_view[0] = -1 }
    assert_raises(RangeError) { u8_view[0] = 256 }

    # :int32
    i32_vals = [-(1 << 31), -42, 0, 123_456, (1 << 31) - 1]
    i32_buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :int32, shape: [i32_vals.length])
    i32_view = PolyDet::TypedView.new(i32_buf)
    assert_equal :int32, i32_view.dtype
    assert_equal 4, i32_view.elem_size
    assert_equal "l<", i32_view.pack_format
    i32_vals.each_with_index { |v, i| i32_view[i] = v }
    assert_equal i32_vals, i32_view.to_a
    assert_equal i32_vals, i32_buf.read_int32_array
    assert_raises(RangeError) { i32_view[0] = -(1 << 31) - 1 }
    assert_raises(RangeError) { i32_view[0] = (1 << 31) }

    # :int64
    i64_vals = [-(1 << 63), -9_000_000_000, 0, 9_000_000_000, (1 << 63) - 1]
    i64_buf = arena.alloc_int64(i64_vals.length, actor_id: 1)
    i64_view = PolyDet::TypedView.new(i64_buf)
    assert_equal :int64, i64_view.dtype
    assert_equal 8, i64_view.elem_size
    assert_equal "q<", i64_view.pack_format
    i64_vals.each_with_index { |v, i| i64_view[i] = v }
    assert_equal i64_vals, i64_view.to_a
    assert_equal i64_vals, i64_buf.read_int64_array
    assert_raises(RangeError) { i64_view[0] = -(1 << 63) - 1 }
    assert_raises(RangeError) { i64_view[0] = (1 << 63) }

    # :float32
    f32_vals = [-3.5, -0.0, 0.0, 1.25, 16_777_216.0]
    f32_buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :float32, shape: [f32_vals.length])
    f32_view = PolyDet::TypedView.new(f32_buf)
    assert_equal :float32, f32_view.dtype
    assert_equal 4, f32_view.elem_size
    assert_equal "e", f32_view.pack_format
    f32_vals.each_with_index { |v, i| f32_view[i] = v }
    assert_equal f32_vals, f32_view.to_a
    assert_equal f32_vals, f32_buf.read_float32_array
    assert_operator(1.0 / f32_view[1], :<, 0.0) # -0.0 sign preserved

    # :float64
    f64_vals = [-1.0e12, -0.0, 0.0, Math::PI, Float::MIN, Float::MAX, Float::INFINITY, -Float::INFINITY]
    f64_buf = arena.alloc_float64(f64_vals.length + 1, actor_id: 1)
    f64_view = PolyDet::TypedView.new(f64_buf)
    assert_equal :float64, f64_view.dtype
    assert_equal 8, f64_view.elem_size
    assert_equal "E", f64_view.pack_format
    f64_vals.each_with_index { |v, i| f64_view[i] = v }
    f64_view[f64_vals.length] = Float::NAN
    f64_vals.each_with_index { |v, i| assert_equal v, f64_view[i] }
    assert_operator(1.0 / f64_view[1], :<, 0.0)
    assert f64_view[f64_vals.length].nan?

    # Construction error handling
    assert_raises(TypeError) { PolyDet::TypedView.new("not_a_buffer") }
    assert_raises(ArgumentError) { PolyDet::TypedView.new(bytes_buf, dtype: :unknown_dtype) }
    assert_raises(ArgumentError) { PolyDet::TypedView.new(bytes_buf, dtype: :float64) } # 6 bytes not divisible by 8
  end

  def test_bounds_checks_and_zero_dim_scalar
    arena, = create_arena("bounds")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_float64([2, 3], actor_id: 1)
    view = PolyDet::TypedView.new(buf)
    assert_equal 6, view.length
    assert_equal 6, view.size
    assert_equal 6, view.count

    assert_raises(RangeError) { view[-1] }
    assert_raises(RangeError) { view[6] }
    assert_raises(RangeError) { view[-1] = 1.0 }
    assert_raises(RangeError) { view[6] = 1.0 }

    assert_raises(ArgumentError) { view.at(0) }
    assert_raises(ArgumentError) { view.at(0, 0, 0) }
    assert_raises(ArgumentError) { view.set(0, 1.0) }
    assert_raises(RangeError) { view.at(-1, 0) }
    assert_raises(RangeError) { view.at(2, 0) }
    assert_raises(RangeError) { view.at(0, -1) }
    assert_raises(RangeError) { view.at(0, 3) }
    assert_raises(RangeError) { view.set(2, 1, 9.0) }

    assert_raises(RangeError) { PolyDet::TypedView.new(buf, shape: [7]) }
    assert_raises(ArgumentError) { PolyDet::TypedView.new(buf, shape: [-1, 3]) }
    assert_raises(ArgumentError) { PolyDet::TypedView.new(buf, shape: [2, 3], strides: [8]) }
    assert_raises(ArgumentError) { PolyDet::TypedView.new(buf, shape: [2, 3], strides: [24, -8]) }

    # 0-D scalar buffer
    scalar_buf = arena.alloc_float64([], actor_id: 1)
    scalar = PolyDet::TypedView.new(scalar_buf)
    assert_equal [], scalar.shape
    assert_equal [], scalar.strides
    assert_equal 0, scalar.ndim
    assert_equal 1, scalar.length
    assert scalar.contiguous?

    scalar.set(Math::PI)
    assert_equal Math::PI, scalar.at
    assert_equal Math::PI, scalar[0]
    assert_equal Math::PI, scalar.sum_f64
    assert_raises(ArgumentError) { scalar.at(0) }
    assert_raises(RangeError) { scalar[1] }

    # 0-element shape override
    empty_view = PolyDet::TypedView.new(buf, shape: [0, 3])
    assert empty_view.empty?
    assert_equal 0, empty_view.length
    assert_equal 0.0, empty_view.sum_f64
    assert_equal 0.0, empty_view.dot(empty_view)
    assert_same empty_view, empty_view.fill!(5.0)
    assert_equal [], empty_view.to_a
    assert_raises(RangeError) { empty_view[0] }
  end

  def test_nd_at_set_and_custom_strides
    arena, = create_arena("nd_strided")
    arena.register_actor(1, runtime: :ruby)

    # 3-D contiguous [2, 3, 4]
    buf3 = arena.alloc_int64([2, 3, 4], actor_id: 1)
    v3 = PolyDet::TypedView.new(buf3)
    assert_equal 3, v3.ndim
    assert_equal [2, 3, 4], v3.shape
    assert_equal [96, 32, 8], v3.strides
    assert v3.contiguous?

    2.times do |i|
      3.times do |j|
        4.times do |k|
          v3.set(i, j, k, i * 100 + j * 10 + k)
        end
      end
    end

    assert_equal 123, v3.at(1, 2, 3)
    assert_equal 123, v3[1 * 12 + 2 * 4 + 3]

    # 4-D contiguous [2, 2, 2, 2]
    buf4 = arena.alloc_buffer(nil, actor_id: 1, dtype: :float32, shape: [2, 2, 2, 2])
    v4 = PolyDet::TypedView.new(buf4)
    assert_equal 4, v4.ndim
    v4.set(1, 0, 1, 1, 7.5)
    assert_equal 7.5, v4.at(1, 0, 1, 1)
    assert_equal 7.5, v4[1 * 8 + 0 * 4 + 1 * 2 + 1]

    # Non-contiguous strided 2-D view: shape [2, 3], element size 4, row stride 32, col stride 8
    strided_buf = arena.alloc_buffer(64, actor_id: 1, dtype: :int32, shape: [2, 3], strides: [32, 8])
    strided_buf.write_bytes("\x7f".b * 64, 0)
    sv = PolyDet::TypedView.new(strided_buf)
    refute sv.contiguous?
    assert_equal [2, 3], sv.shape
    assert_equal [32, 8], sv.strides
    assert_equal 6, sv.length

    sv.set(0, 0, 1)
    sv.set(0, 1, 2)
    sv.set(0, 2, 3)
    sv.set(1, 0, 4)
    sv.set(1, 1, 5)
    sv.set(1, 2, 6)

    assert_equal [1, 2, 3, 4, 5, 6], sv.to_a
    assert_equal 21.0, sv.sum_f64
    assert_equal 91.0, sv.dot(sv)
    # Verify padding gap bytes between strided elements were untouched
    assert_equal "\x7f\x7f\x7f\x7f".b, strided_buf.read_bytes(4, 4)
    assert_equal "\x7f\x7f\x7f\x7f".b, strided_buf.read_bytes(24, 4)

    chunks = []
    sv.each_chunk(4) { |c| chunks << c }
    assert_equal [[1, 2, 3, 4], [5, 6]], chunks

    sv.fill!(10)
    assert_equal [10, 10, 10, 10, 10, 10], sv.to_a
    assert_equal "\x7f\x7f\x7f\x7f".b, strided_buf.read_bytes(4, 4)
  end

  def test_enumerable_each_and_each_chunk
    arena, = create_arena("enum")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_buffer(nil, actor_id: 1, dtype: :int32, shape: [10])
    view = PolyDet::TypedView.new(buf)
    10.times { |i| view[i] = i + 1 }

    assert_kind_of Enumerable, view
    assert_equal (1..10).to_a, view.to_a
    assert_equal [2, 4, 6, 8, 10], view.select(&:even?)
    assert_equal 5, view.count(&:even?)
    assert_equal 1, view.count(7)
    assert_equal 10, view.count

    enum = view.each
    assert_kind_of Enumerator, enum
    assert_equal [1, 2, 3], enum.take(3)
    assert_same view, view.each { |_x| }

    chunks = []
    ret = view.each_chunk(3) { |chunk| chunks << chunk }
    assert_same view, ret
    assert_equal [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10]], chunks

    chunk_enum = view.each_chunk(4)
    assert_kind_of Enumerator, chunk_enum
    assert_equal [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]], chunk_enum.to_a

    assert_raises(ArgumentError) { view.each_chunk(0) }
    assert_raises(ArgumentError) { view.each_chunk(-5) }
  end

  def test_fill_sum_dot_and_zero_array_allocations
    arena, = create_arena("math_zero_array")
    arena.register_actor(1, runtime: :ruby)

    # Test fill!, sum_f64, dot across all dtypes
    u8_a = PolyDet::TypedView.new(arena.alloc_buffer(nil, actor_id: 1, dtype: :uint8, shape: [5]))
    u8_a.fill!(3)
    assert_equal [3, 3, 3, 3, 3], u8_a.to_a
    assert_equal 15.0, u8_a.sum_f64

    i32_b = PolyDet::TypedView.new(arena.alloc_buffer(nil, actor_id: 1, dtype: :int32, shape: [5]))
    i32_b.fill!(-2)
    assert_equal [-2, -2, -2, -2, -2], i32_b.to_a
    assert_equal(-10.0, i32_b.sum_f64)
    assert_equal(-30.0, u8_a.dot(i32_b))

    i64_c = PolyDet::TypedView.new(arena.alloc_int64(5, actor_id: 1))
    i64_c.fill!(4)
    assert_equal 20.0, i64_c.sum_f64
    assert_equal(-40.0, i32_b.dot(i64_c))

    f32_d = PolyDet::TypedView.new(arena.alloc_buffer(nil, actor_id: 1, dtype: :float32, shape: [5]))
    f32_d.fill!(1.5)
    assert_equal 7.5, f32_d.sum_f64
    assert_equal 30.0, f32_d.dot(i64_c)

    f64_e = PolyDet::TypedView.new(arena.alloc_float64(5, actor_id: 1))
    f64_e.fill!(2.25)
    assert_equal 11.25, f64_e.sum_f64
    assert_equal 16.875, f64_e.dot(f32_d)
    assert_equal 25.3125, f64_e.dot(f64_e)

    # Error checks on dot
    f64_short = PolyDet::TypedView.new(arena.alloc_float64(4, actor_id: 1))
    assert_raises(ArgumentError) { f64_e.dot(f64_short) }
    assert_raises(TypeError) { f64_e.dot([1.0, 2.0, 3.0, 4.0, 5.0]) }

    # Verify zero intermediate Ruby Array allocations in fill!, sum_f64, and dot
    big_a = PolyDet::TypedView.new(arena.alloc_float64(4096, actor_id: 1))
    big_b = PolyDet::TypedView.new(arena.alloc_float64(4096, actor_id: 1))

    # Warm up
    big_a.fill!(1.5)
    big_b.fill!(2.0)
    big_a.sum_f64
    big_a.dot(big_b)

    assert_equal 0, count_array_allocations { big_a.fill!(1.25) }
    assert_equal 0, count_array_allocations { u8_a.fill!(7) }
    assert_equal 0, count_array_allocations { i32_b.fill!(-9) }
    assert_equal 0, count_array_allocations { i64_c.fill!(11) }
    assert_equal 0, count_array_allocations { f32_d.fill!(0.5) }
    assert_equal 0, count_array_allocations { big_a.sum_f64 }
    assert_equal 0, count_array_allocations { big_a.dot(big_b) }
  end

  def test_struct_view_schemas_offsets_and_zero_hydration
    arena, = create_arena("struct_view")
    arena.register_actor(1, runtime: :ruby)

    # Hash schema (packed: 8 + 8 + 8 + 16 = 40 bytes per record)
    schema = { id: :u64, delta: :i64, score: :f64, tag: [:str, 16] }
    buf = arena.alloc_bytes(40 * 4, actor_id: 1)
    sv = PolyDet::StructView.new(buf.pointer, schema)

    assert_equal 40, sv.record_size
    assert_equal 4, sv.record_count
    assert_equal %i[id delta score tag], sv.field_names
    assert_equal 0, sv.offset_of(:id)
    assert_equal 8, sv.offset_of(:delta)
    assert_equal 16, sv.offset_of(:score)
    assert_equal 24, sv.offset_of(:tag)

    sv.set_field(0, :id, (1 << 64) - 1)
    sv.set_field(0, :delta, -(1 << 63))
    sv.set_field(0, :score, -42.125)
    sv.set_field(0, :tag, "first_tag")

    assert_equal((1 << 64) - 1, sv.field(0, :id))
    assert_equal(-(1 << 63), sv.field(0, :delta))
    assert_equal(-42.125, sv.field(0, :score))
    assert_equal "first_tag", sv.field(0, :tag)

    # Overwriting with shorter string clears trailing bytes
    sv.set_field(0, :tag, "hi")
    assert_equal "hi", sv.field(0, :tag)
    assert_equal "hi" + ("\x00" * 14), sv.pointer[24, 16]

    # Full 16-byte string without NUL terminator
    sv.set_field(1, :tag, "0123456789abcdef")
    assert_equal "0123456789abcdef", sv.field(1, "tag")

    # Zero-hydration check: place invalid UTF-8 / arbitrary sentinel bytes in record 2's :tag,
    # and verify reading/writing :id and :score only touches exact byte offsets without touching :tag.
    sentinel = "\xff\xfe\xfd\xfc".b * 4
    sv.pointer[2 * 40 + 24, 16] = sentinel
    sv.set_field(2, :id, 777)
    sv.set_field(2, :score, 99.5)
    assert_equal 777, sv.field(2, :id)
    assert_equal 99.5, sv.field(2, :score)
    assert_equal sentinel, sv.pointer[2 * 40 + 24, 16]
    assert_equal sentinel, sv.field(2, :tag) # falls back cleanly to binary string

    # Array schema + C-aligned mode (u64 @ 0, str(10) @ 8..18, i64 @ 24..32 => record_size 32)
    aligned_ptr = Fiddle::Pointer.malloc(32 * 3, Fiddle::RUBY_FREE)
    aligned_sv = PolyDet::StructView.new(
      aligned_ptr,
      [[:id, :u64], [:code, :str, 10], [:val, :i64]],
      align: true
    )
    assert_equal 32, aligned_sv.record_size
    assert_equal 3, aligned_sv.record_count
    assert_equal 0, aligned_sv.offset_of(:id)
    assert_equal 8, aligned_sv.offset_of(:code)
    assert_equal 24, aligned_sv.offset_of(:val)
    aligned_sv.set_field(2, :val, -999)
    assert_equal(-999, aligned_sv.field(2, :val))

    # Zero-allocation scalar field reads/writes
    measure_allocs { sv.field(2, :score); sv.set_field(2, :score, 12.5) }
    v = 0.0
    field_allocs = measure_allocs do
      v = sv.field(2, :score)
      sv.set_field(2, :score, 13.5)
    end
    assert_equal 12.5, v
    assert_equal 0, field_allocs

    # Bounds and validation checks
    assert_raises(RangeError) { sv.field(-1, :id) }
    assert_raises(RangeError) { sv.field(4, :id) }
    assert_raises(RangeError) { sv.set_field(4, :id, 1) }
    assert_raises(ArgumentError) { sv.field(0, :missing) }
    assert_raises(ArgumentError) { sv.field(0, "missing") }
    assert_raises(RangeError) { sv.set_field(0, :tag, "x" * 17) }
    assert_raises(RangeError) { sv.set_field(0, :id, -1) }
    assert_raises(RangeError) { sv.set_field(0, :id, 1 << 64) }
    assert_raises(RangeError) { sv.set_field(0, :delta, 1 << 63) }
    assert_raises(ArgumentError) { PolyDet::StructView.new(Fiddle::NULL, schema) }
    assert_raises(RangeError) { PolyDet::StructView.new(buf.pointer, schema, record_count: 5) }
    assert_raises(ArgumentError) { PolyDet::StructView.new(buf.pointer, { bad: :bool }) }
    assert_raises(ArgumentError) { PolyDet::StructView.new(buf.pointer, { bad_str: :str }) }
  end

  def test_arena_close_and_gc_lifetime_safety
    arena, = create_arena("lifetime")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_float64(8, actor_id: 1)
    view = PolyDet::TypedView.new(buf)
    view.fill!(3.5)

    sbuf = arena.alloc_bytes(48, actor_id: 1)
    sview = PolyDet::StructView.new(sbuf, { id: :u64, score: :f64, label: [:str, 8] })
    sview.set_field(1, :id, 42)
    sview.set_field(1, :score, 6.25)
    sview.set_field(1, :label, "pinned")

    arena.close
    assert arena.closed?
    assert_raises(PolyDet::Error) { buf.read_float64_array }
    assert_raises(PolyDet::Error) { PolyDet::TypedView.new(buf) }

    GC.start
    GC.compact if GC.respond_to?(:compact)

    # Pinned Fiddle::Pointer leases keep mmap alive after arena.close + GC.start
    assert_equal 28.0, view.sum_f64
    view[0] = 10.5
    assert_equal 35.0, view.sum_f64

    assert_equal 42, sview.field(1, :id)
    assert_equal 6.25, sview.field(1, :score)
    assert_equal "pinned", sview.field(1, :label)
    sview.set_field(1, :label, "alive")
    assert_equal "alive", sview.field(1, :label)

    # Ephemeral arena & buffer GC'd while TypedView remains live
    ephemeral_view = build_ephemeral_view(unique_arena_path("ephemeral_tv"))
    GC.start
    GC.start
    assert_equal 16.0, ephemeral_view.sum_f64
    ephemeral_view[0] = 5.0
    assert_equal 19.0, ephemeral_view.sum_f64
  end

  def test_gc_stat_allocation_proof_65536_float64s
    n = 65_536
    arena, = create_arena("alloc_proof_65k")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_float64(n, actor_id: 1)
    view = PolyDet::TypedView.new(buf)

    # Populate 65,536 float64s cleanly using zero-alloc TypedView writes
    expected_sum = 0.0
    n.times do |i|
      v = ((i % 250) - 100) * 0.25
      view[i] = v
      expected_sum += v
    end

    # Warm up measure_allocs, baseline path, and TypedView hot loops
    baseline_sum = 0.0
    typed_sum = 0.0
    measure_allocs { baseline_sum = buf.read_float64_array.sum }
    measure_allocs { typed_sum = view.sum_f64 }
    measure_allocs { view.dot(view) }
    assert_in_delta expected_sum, baseline_sum, 1e-6
    assert_in_delta expected_sum, typed_sum, 1e-6

    baseline_allocs = measure_allocs { baseline_sum = buf.read_float64_array.sum }
    typed_allocs = measure_allocs { typed_sum = view.sum_f64 }
    dot_allocs = measure_allocs { view.dot(view) }

    measure_allocs { view.fill!(1.5) }
    fill_allocs = measure_allocs { view.fill!(1.5) }

    assert_in_delta expected_sum, baseline_sum, 1e-6
    assert_in_delta expected_sum, typed_sum, 1e-6

    assert_operator baseline_allocs, :>, 0
    assert_equal 0, typed_allocs
    assert_equal 0, dot_allocs
    assert_equal 0, fill_allocs
    assert_operator baseline_allocs, :>, typed_allocs * 10
  end

  def test_concurrent_threads_and_explicit_struct_offsets
    arena, = create_arena("threads_and_offsets")
    arena.register_actor(1, runtime: :ruby)

    buf = arena.alloc_float64(2048, actor_id: 1)
    view = PolyDet::TypedView.new(buf)
    2048.times { |i| view[i] = (i + 1) * 0.5 }
    expected = view.sum_f64
    expected_dot = view.dot(view)

    threads = Array.new(4) do
      Thread.new do
        20.times do
          assert_in_delta expected, view.sum_f64, 1e-6
          assert_in_delta expected_dot, view.dot(view), 1e-6
        end
      end
    end
    threads.each(&:join)

    # Explicit offset + Hash field spec in StructView
    ptr = Fiddle::Pointer.malloc(64, Fiddle::RUBY_FREE)
    ptr[0, 64] = "\xaa".b * 64
    sv = PolyDet::StructView.new(
      ptr,
      {
        id: { type: :u64, offset: 0 },
        score: { type: :f64, offset: 16 },
        name: { type: :str, size: 12, offset: 24 }
      },
      record_size: 40,
      record_count: 1
    )
    assert_equal 40, sv.record_size
    assert_equal 1, sv.record_count
    sv.set_field(0, :id, 99)
    sv.set_field(0, :score, 3.25)
    sv.set_field(0, :name, "ok")
    assert_equal 99, sv.field(0, :id)
    assert_equal 3.25, sv.field(0, :score)
    assert_equal "ok", sv.field(0, :name)
    # Gap bytes [8, 16) untouched
    assert_equal "\xaa".b * 8, ptr[8, 8]
  end

  private

  def create_sandbox_dir
    if File.directory?("/dev/shm") && File.writable?("/dev/shm")
      Dir.mktmpdir("polydet_tv_test_", "/dev/shm")
    else
      Dir.mktmpdir("polydet_tv_test_")
    end
  rescue SystemCallError
    Dir.mktmpdir("polydet_tv_test_")
  end

  def unique_arena_path(label)
    @counter += 1
    path = File.join(@sandbox_dir, "tv_test_#{Process.pid}_#{object_id}_#{@counter}_#{label}.arena")
    @arena_paths << path
    PolyDet.unlink(path, missing_ok: true)
    path
  end

  def create_arena(label, bytes: TEST_ARENA_BYTES, ring_capacity: TEST_RING_CAP, seed: 42)
    path = unique_arena_path(label)
    arena = PolyDet::Arena.create(path, bytes, ring_capacity: ring_capacity, seed: seed)
    @arenas << arena
    [arena, path]
  end

  def build_ephemeral_view(path)
    arena = PolyDet::Arena.create(path, TEST_ARENA_BYTES, ring_capacity: TEST_RING_CAP, seed: 77)
    arena.register_actor(1, runtime: :ruby)
    buf = arena.alloc_float64(8, actor_id: 1)
    view = PolyDet::TypedView.new(buf)
    view.fill!(2.0)
    view
  end

  def count_array_allocations
    GC.start
    before = ObjectSpace.count_objects[:T_ARRAY]
    yield
    after = ObjectSpace.count_objects[:T_ARRAY]
    after - before
  end

  def measure_allocs
    GC.start
    before = GC.stat(:total_allocated_objects)
    yield
    after = GC.stat(:total_allocated_objects)
    after - before
  end
end

# frozen_string_literal: true

require "fiddle"

unless defined?(PolyDet::Buffer)
  module PolyDet
    TYPED_VIEW_LOADED = true
  end

  begin
    require "polydet"
  rescue LoadError
    require_relative "../polydet"
  end
end

module PolyDet
  # Internal zero-allocation Fiddle/libc helpers shared by TypedView and StructView.
  module TypedViewSupport
    SCRATCH_BYTES = 4096
    INT32_MIN = -(1 << 31)
    INT32_MAX = (1 << 31) - 1
    INT64_MIN = -(1 << 63)
    INT64_MAX = (1 << 63) - 1
    UINT64_MAX = (1 << 64) - 1

    LIBC = Fiddle.dlopen(nil)
    MEMCPY = Fiddle::Function.new(
      LIBC["memcpy"],
      [Fiddle::TYPE_UINTPTR_T, Fiddle::TYPE_UINTPTR_T, Fiddle::TYPE_SIZE_T],
      Fiddle::TYPE_VOID
    )
    MEMSET = Fiddle::Function.new(
      LIBC["memset"],
      [Fiddle::TYPE_UINTPTR_T, Fiddle::TYPE_INT, Fiddle::TYPE_SIZE_T],
      Fiddle::TYPE_VOID
    )

    I32_FMTS = Array.new(SCRATCH_BYTES / 4) { |i| "@#{i * 4}l<".freeze }.freeze
    F32_FMTS = Array.new(SCRATCH_BYTES / 4) { |i| "@#{i * 4}e".freeze }.freeze
    I64_FMTS = Array.new(SCRATCH_BYTES / 8) { |i| "@#{i * 8}q<".freeze }.freeze
    F64_FMTS = Array.new(SCRATCH_BYTES / 8) { |i| "@#{i * 8}E".freeze }.freeze

    # Per-thread reusable scratch buffers; chunk_a/chunk_b exceed Ruby's embedded
    # string limit so their C heap addresses remain pinned across GC compaction.
    class Scratch
      attr_reader :chunk_a, :chunk_a_addr, :chunk_b, :chunk_b_addr,
                  :elem1, :elem4, :elem8

      def initialize
        @chunk_a = "\0".b * SCRATCH_BYTES
        @chunk_a_addr = Fiddle::Pointer[@chunk_a].to_i
        @chunk_b = "\0".b * SCRATCH_BYTES
        @chunk_b_addr = Fiddle::Pointer[@chunk_b].to_i
        @elem1 = "\0".b * 1
        @elem4 = "\0".b * 4
        @elem8 = "\0".b * 8
      end

      def elem_for(width)
        case width
        when 1 then @elem1
        when 4 then @elem4
        when 8 then @elem8
        else
          raise ArgumentError, "unsupported element width: #{width}"
        end
      end
    end

    module_function

    def scratch
      Thread.current[:_polydet_typed_view_scratch] ||= Scratch.new
    end

    # Array-free, Bignum-free IEEE-754 binary64 encoder writing directly into `str[0, 8]`.
    def write_f64_into(str, value)
      f = Float(value)
      if f.nan?
        write_u32_le(str, 0, 0)
        write_u32_le(str, 0x7FF8_0000, 4)
        return
      end
      if f.infinite?
        write_u32_le(str, 0, 0)
        write_u32_le(str, f > 0.0 ? 0x7FF0_0000 : 0xFFF0_0000, 4)
        return
      end
      if f == 0.0
        write_u32_le(str, 0, 0)
        write_u32_le(str, (1.0 / f) < 0.0 ? 0x8000_0000 : 0, 4)
        return
      end

      sign = f < 0.0 ? 1 : 0
      av = f.abs
      e = Math.log2(av).floor
      e += 1 while Math.ldexp(av, -e) >= 2.0
      e -= 1 while Math.ldexp(av, -e) < 1.0

      if e < -1022
        mant = Math.ldexp(av, 1074).to_i
        write_u32_le(str, mant & 0xFFFF_FFFF, 0)
        write_u32_le(str, (sign << 31) | (mant >> 32), 4)
      else
        mant = Math.ldexp(av, 52 - e).to_i & 0x000F_FFFF_FFFF_FFFF
        write_u32_le(str, mant & 0xFFFF_FFFF, 0)
        write_u32_le(str, (sign << 31) | ((e + 1023) << 20) | (mant >> 32), 4)
      end
    end

    # Array-free, Bignum-free IEEE-754 binary64 -> binary32 round-to-nearest-even encoder.
    def f32_to_u32(value)
      f = Float(value)
      return 0x7FC0_0000 if f.nan?
      if f.infinite?
        return f > 0.0 ? 0x7F80_0000 : 0xFF80_0000
      end
      return ((1.0 / f) < 0.0 ? 0x8000_0000 : 0) if f == 0.0

      sign = f < 0.0 ? 1 : 0
      av = f.abs
      e = Math.log2(av).floor
      e += 1 while Math.ldexp(av, -e) >= 2.0
      e -= 1 while Math.ldexp(av, -e) < 1.0
      return sign << 31 if e < -1022

      frac64 = Math.ldexp(av, 52 - e).to_i & 0x000F_FFFF_FFFF_FFFF
      exp32 = e + 127
      sig53 = 0x0010_0000_0000_0000 | frac64

      if exp32 >= 255
        (sign << 31) | 0x7F80_0000
      elsif exp32 <= 0
        shift = 29 + (1 - exp32)
        return sign << 31 if shift > 54

        q = sig53 >> shift
        rem = sig53 & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        q += 1 if rem > half || (rem == half && (q & 1) == 1)
        (sign << 31) | q
      else
        q = sig53 >> 29
        rem = sig53 & 0x1FFF_FFFF
        half = 0x1000_0000
        q += 1 if rem > half || (rem == half && (q & 1) == 1)
        if q >= 0x0100_0000
          q >>= 1
          exp32 += 1
          return (sign << 31) | 0x7F80_0000 if exp32 >= 255
        end
        (sign << 31) | (exp32 << 23) | (q & 0x007F_FFFF)
      end
    end

    def write_u32_le(str, val, offset = 0)
      str.setbyte(offset, val & 0xFF)
      str.setbyte(offset + 1, (val >> 8) & 0xFF)
      str.setbyte(offset + 2, (val >> 16) & 0xFF)
      str.setbyte(offset + 3, (val >> 24) & 0xFF)
    end

    def write_u64_le(str, val)
      write_u32_le(str, val & 0xFFFF_FFFF, 0)
      write_u32_le(str, (val >> 32) & 0xFFFF_FFFF, 4)
    end

    def encode_scalar_into(str, dtype, val)
      case dtype
      when :uint8
        v = Integer(val)
        raise RangeError, "uint8 value #{v} out of range (0..255)" if v < 0 || v > 255

        str.setbyte(0, v)
      when :int32
        v = Integer(val)
        raise RangeError, "int32 value #{v} out of range" if v < INT32_MIN || v > INT32_MAX

        write_u32_le(str, v)
      when :int64, :i64
        v = Integer(val)
        raise RangeError, "int64 value #{v} out of range" if v < INT64_MIN || v > INT64_MAX

        write_u64_le(str, v)
      when :u64
        v = Integer(val)
        raise RangeError, "u64 value #{v} out of range" if v < 0 || v > UINT64_MAX

        write_u64_le(str, v)
      when :float32
        write_u32_le(str, f32_to_u32(val))
      when :float64, :f64
        write_f64_into(str, val)
      else
        raise ArgumentError, "unsupported dtype: #{dtype.inspect}"
      end
      str
    end
  end
  private_constant :TypedViewSupport

  # Zero-copy, pinned-pointer typed N-D view over a `PolyDet::Buffer`.
  # Holds a single `Fiddle::Pointer` arena lease so hot loops bypass per-element
  # FFI calls, mutex locks, and intermediate Ruby Array allocations.
  class TypedView
    include Enumerable

    DTypeSpec = Struct.new(:symbol, :dtype_id, :elem_size, :pack_format,
                           :unpack_star_format, :chunk_elems, :fmts, keyword_init: true)
    private_constant :DTypeSpec

    UINT8_SPEC = DTypeSpec.new(
      symbol: :uint8,
      dtype_id: DType::UINT8,
      elem_size: 1,
      pack_format: "C",
      unpack_star_format: "C*",
      chunk_elems: TypedViewSupport::SCRATCH_BYTES,
      fmts: nil
    ).freeze

    INT32_SPEC = DTypeSpec.new(
      symbol: :int32,
      dtype_id: DType::INT32,
      elem_size: 4,
      pack_format: "l<",
      unpack_star_format: "l<*",
      chunk_elems: TypedViewSupport::SCRATCH_BYTES / 4,
      fmts: TypedViewSupport::I32_FMTS
    ).freeze

    INT64_SPEC = DTypeSpec.new(
      symbol: :int64,
      dtype_id: DType::INT64,
      elem_size: 8,
      pack_format: "q<",
      unpack_star_format: "q<*",
      chunk_elems: TypedViewSupport::SCRATCH_BYTES / 8,
      fmts: TypedViewSupport::I64_FMTS
    ).freeze

    FLOAT32_SPEC = DTypeSpec.new(
      symbol: :float32,
      dtype_id: DType::FLOAT32,
      elem_size: 4,
      pack_format: "e",
      unpack_star_format: "e*",
      chunk_elems: TypedViewSupport::SCRATCH_BYTES / 4,
      fmts: TypedViewSupport::F32_FMTS
    ).freeze

    FLOAT64_SPEC = DTypeSpec.new(
      symbol: :float64,
      dtype_id: DType::FLOAT64,
      elem_size: 8,
      pack_format: "E",
      unpack_star_format: "E*",
      chunk_elems: TypedViewSupport::SCRATCH_BYTES / 8,
      fmts: TypedViewSupport::F64_FMTS
    ).freeze

    DTYPE_SPECS = {
      DType::BYTES => UINT8_SPEC,
      DType::UINT8 => UINT8_SPEC,
      DType::INT32 => INT32_SPEC,
      DType::INT64 => INT64_SPEC,
      DType::FLOAT32 => FLOAT32_SPEC,
      DType::FLOAT64 => FLOAT64_SPEC
    }.freeze
    private_constant :DTYPE_SPECS, :UINT8_SPEC, :INT32_SPEC, :INT64_SPEC, :FLOAT32_SPEC, :FLOAT64_SPEC

    attr_reader :buffer, :pointer, :dtype, :dtype_id, :elem_size, :pack_format,
                :shape, :strides, :ndim, :length, :byte_size

    alias size length

    def initialize(buffer, dtype: nil, shape: nil, strides: nil)
      raise TypeError, "expected PolyDet::Buffer, got #{buffer.class}" unless buffer.is_a?(PolyDet::Buffer)

      raw_dtype = dtype.nil? ? buffer.dtype : dtype
      if raw_dtype.is_a?(Symbol) && !DType::SYMBOL_MAP.key?(raw_dtype)
        raise ArgumentError, "unknown dtype: #{raw_dtype.inspect}"
      end

      resolved_id = DType.resolve(raw_dtype)
      spec = DTYPE_SPECS.fetch(resolved_id) do
        raise ArgumentError, "unsupported dtype: #{dtype.inspect}"
      end

      @buffer = buffer
      @spec = spec
      @dtype = spec.symbol
      @dtype_id = spec.dtype_id
      @elem_size = spec.elem_size
      @pack_format = spec.pack_format
      @unpack_star_format = spec.unpack_star_format
      @chunk_elems = spec.chunk_elems
      @fmts = spec.fmts

      # Pin one Fiddle::Pointer lease for the lifetime of this TypedView.
      @ptr = buffer.pointer
      @base_addr = @ptr.to_i
      @ptr_size = @ptr.size

      resolved_shape, resolved_strides = resolve_layout(buffer, dtype, shape, strides)
      @shape = resolved_shape.freeze
      @strides = resolved_strides.freeze
      @ndim = @shape.length
      @length = @shape.empty? ? 1 : @shape.reduce(1, :*)
      @byte_size = @length * @elem_size

      validate_extent!
      @contiguous = compute_contiguous?

      # Warm thread-local scratch so the first hot-loop call on this thread allocates 0 objects.
      TypedViewSupport.scratch
    end

    def empty?
      @length == 0
    end

    def contiguous?
      @contiguous
    end

    def count(*args, &block)
      return @length if args.empty? && !block

      super
    end

    def [](idx)
      i = Integer(idx)
      raise RangeError, "index #{i} out of bounds (0...#{@length})" if i < 0 || i >= @length

      read_at_offset(@contiguous ? i * @elem_size : linear_to_byte_offset(i))
    end

    def []=(idx, val)
      i = Integer(idx)
      raise RangeError, "index #{i} out of bounds (0...#{@length})" if i < 0 || i >= @length

      write_at_offset(@contiguous ? i * @elem_size : linear_to_byte_offset(i), val)
    end

    def at(*coords)
      read_at_offset(coords_to_byte_offset(coords))
    end

    def set(*coords, val)
      write_at_offset(coords_to_byte_offset(coords), val)
    end

    def each
      return enum_for(:each) unless block_given?
      return self if @length == 0

      sc = TypedViewSupport.scratch
      buf = sc.chunk_a
      buf_addr = sc.chunk_a_addr

      if @contiguous
        idx = 0
        step = @chunk_elems
        n = @length
        elem_sz = @elem_size
        base = @base_addr

        if @dtype == :uint8
          while idx < n
            rem = n - idx
            cnt = rem > step ? step : rem
            TypedViewSupport::MEMCPY.call(buf_addr, base + idx, cnt)
            j = 0
            while j < cnt
              yield buf.getbyte(j)
              j += 1
            end
            idx += cnt
          end
        else
          fmts = @fmts
          while idx < n
            rem = n - idx
            cnt = rem > step ? step : rem
            TypedViewSupport::MEMCPY.call(buf_addr, base + idx * elem_sz, cnt * elem_sz)
            j = 0
            while j < cnt
              yield buf.unpack1(fmts[j])
              j += 1
            end
            idx += cnt
          end
        end
      else
        i = 0
        n = @length
        while i < n
          yield read_at_offset(linear_to_byte_offset(i))
          i += 1
        end
      end

      self
    end

    def each_chunk(chunk_elems = 1024)
      ce = Integer(chunk_elems)
      raise ArgumentError, "chunk_elems must be positive (got #{ce})" if ce <= 0
      return enum_for(:each_chunk, ce) unless block_given?
      return self if @length == 0

      idx = 0
      n = @length
      if @contiguous
        elem_sz = @elem_size
        star_fmt = @unpack_star_format
        while idx < n
          rem = n - idx
          cnt = rem > ce ? ce : rem
          yield @ptr[idx * elem_sz, cnt * elem_sz].unpack(star_fmt)
          idx += cnt
        end
      else
        while idx < n
          rem = n - idx
          cnt = rem > ce ? ce : rem
          chunk = Array.new(cnt)
          j = 0
          while j < cnt
            chunk[j] = read_at_offset(linear_to_byte_offset(idx + j))
            j += 1
          end
          yield chunk
          idx += cnt
        end
      end

      self
    end

    def fill!(val)
      if @dtype == :uint8
        byte_val = Integer(val)
        raise RangeError, "uint8 value #{byte_val} out of range (0..255)" if byte_val < 0 || byte_val > 255
        return self if @length == 0

        if @contiguous
          TypedViewSupport::MEMSET.call(@base_addr, byte_val, @length)
        else
          i = 0
          n = @length
          base = @base_addr
          while i < n
            TypedViewSupport::MEMSET.call(base + linear_to_byte_offset(i), byte_val, 1)
            i += 1
          end
        end
        return self
      end

      sc = TypedViewSupport.scratch
      buf = sc.chunk_a
      buf_addr = sc.chunk_a_addr
      TypedViewSupport.encode_scalar_into(buf, @dtype, val)
      return self if @length == 0

      elem_sz = @elem_size
      if @contiguous
        total_bytes = @byte_size
        target = total_bytes < TypedViewSupport::SCRATCH_BYTES ? total_bytes : TypedViewSupport::SCRATCH_BYTES
        filled = elem_sz
        while filled < target
          rem = target - filled
          copy_len = filled < rem ? filled : rem
          TypedViewSupport::MEMCPY.call(buf_addr + filled, buf_addr, copy_len)
          filled += copy_len
        end

        off = 0
        base = @base_addr
        while off < total_bytes
          rem = total_bytes - off
          cnt = rem > TypedViewSupport::SCRATCH_BYTES ? TypedViewSupport::SCRATCH_BYTES : rem
          TypedViewSupport::MEMCPY.call(base + off, buf_addr, cnt)
          off += cnt
        end
      else
        i = 0
        n = @length
        base = @base_addr
        while i < n
          TypedViewSupport::MEMCPY.call(base + linear_to_byte_offset(i), buf_addr, elem_sz)
          i += 1
        end
      end

      self
    end

    def sum_f64
      return 0.0 if @length == 0

      sc = TypedViewSupport.scratch
      buf = sc.chunk_a
      buf_addr = sc.chunk_a_addr
      total = 0.0
      n = @length

      if @contiguous
        idx = 0
        step = @chunk_elems
        elem_sz = @elem_size
        base = @base_addr

        if @dtype == :uint8
          while idx < n
            rem = n - idx
            cnt = rem > step ? step : rem
            TypedViewSupport::MEMCPY.call(buf_addr, base + idx, cnt)
            j = 0
            while j < cnt
              total += buf.getbyte(j)
              j += 1
            end
            idx += cnt
          end
        else
          fmts = @fmts
          while idx < n
            rem = n - idx
            cnt = rem > step ? step : rem
            TypedViewSupport::MEMCPY.call(buf_addr, base + idx * elem_sz, cnt * elem_sz)
            j = 0
            while j < cnt
              total += buf.unpack1(fmts[j])
              j += 1
            end
            idx += cnt
          end
        end
      else
        i = 0
        elem_sz = @elem_size
        base = @base_addr
        if @dtype == :uint8
          while i < n
            TypedViewSupport::MEMCPY.call(buf_addr, base + linear_to_byte_offset(i), 1)
            total += buf.getbyte(0)
            i += 1
          end
        else
          fmt = @pack_format
          while i < n
            TypedViewSupport::MEMCPY.call(buf_addr, base + linear_to_byte_offset(i), elem_sz)
            total += buf.unpack1(fmt)
            i += 1
          end
        end
      end

      total
    end

    def dot(other)
      raise TypeError, "expected PolyDet::TypedView, got #{other.class}" unless other.is_a?(TypedView)
      raise ArgumentError, "length mismatch: #{@length} != #{other.length}" unless @length == other.length
      return 0.0 if @length == 0

      sc = TypedViewSupport.scratch
      buf_a = sc.chunk_a
      addr_a = sc.chunk_a_addr
      buf_b = sc.chunk_b
      addr_b = sc.chunk_b_addr

      total = 0.0
      n = @length
      sz_a = @elem_size
      sz_b = other.elem_size
      base_a = @base_addr
      base_b = other.base_addr

      if @contiguous && other.contiguous?
        idx = 0
        step = @chunk_elems < other.chunk_elems ? @chunk_elems : other.chunk_elems
        fmts_a = @fmts
        fmts_b = other.fmts
        u8_a = @dtype == :uint8
        u8_b = other.dtype == :uint8

        if !u8_a && !u8_b && @dtype == :float64 && other.dtype == :float64
          while idx < n
            rem = n - idx
            cnt = rem > step ? step : rem
            TypedViewSupport::MEMCPY.call(addr_a, base_a + idx * 8, cnt * 8)
            TypedViewSupport::MEMCPY.call(addr_b, base_b + idx * 8, cnt * 8)
            j = 0
            while j < cnt
              fmt = fmts_a[j]
              total += buf_a.unpack1(fmt) * buf_b.unpack1(fmt)
              j += 1
            end
            idx += cnt
          end
        else
          while idx < n
            rem = n - idx
            cnt = rem > step ? step : rem
            TypedViewSupport::MEMCPY.call(addr_a, base_a + idx * sz_a, cnt * sz_a)
            TypedViewSupport::MEMCPY.call(addr_b, base_b + idx * sz_b, cnt * sz_b)
            j = 0
            while j < cnt
              va = u8_a ? buf_a.getbyte(j) : buf_a.unpack1(fmts_a[j])
              vb = u8_b ? buf_b.getbyte(j) : buf_b.unpack1(fmts_b[j])
              total += va * vb
              j += 1
            end
            idx += cnt
          end
        end
      else
        i = 0
        u8_a = @dtype == :uint8
        u8_b = other.dtype == :uint8
        fmt_a = @pack_format
        fmt_b = other.pack_format
        contig_a = @contiguous
        contig_b = other.contiguous?

        while i < n
          off_a = contig_a ? i * sz_a : linear_to_byte_offset(i)
          off_b = contig_b ? i * sz_b : other.linear_to_byte_offset(i)
          TypedViewSupport::MEMCPY.call(addr_a, base_a + off_a, sz_a)
          TypedViewSupport::MEMCPY.call(addr_b, base_b + off_b, sz_b)
          va = u8_a ? buf_a.getbyte(0) : buf_a.unpack1(fmt_a)
          vb = u8_b ? buf_b.getbyte(0) : buf_b.unpack1(fmt_b)
          total += va * vb
          i += 1
        end
      end

      total
    end

    def inspect
      "#<PolyDet::TypedView dtype=#{@dtype} shape=#{@shape.inspect} strides=#{@strides.inspect} length=#{@length}>"
    end

    protected

    attr_reader :base_addr, :chunk_elems, :fmts

    def linear_to_byte_offset(idx)
      rem = idx
      offset = 0
      d = @ndim - 1
      while d >= 0
        dim = @shape[d]
        coord = rem % dim
        rem /= dim
        offset += coord * @strides[d]
        d -= 1
      end
      offset
    end

    private

    def resolve_layout(buffer, explicit_dtype, explicit_shape, explicit_strides)
      if explicit_shape.nil?
        if !buffer.shape.empty?
          if explicit_dtype.nil? || @elem_size == DType.byte_size(buffer.dtype)
            shape_arr = buffer.shape.dup
            strides_arr = explicit_strides.nil? ? buffer.strides.dup : parse_non_neg_ints(explicit_strides, :strides)
          elsif buffer.shape.length == 1 && buffer.strides == [DType.byte_size(buffer.dtype)]
            raise ArgumentError, "buffer size #{@ptr_size} is not divisible by #{@elem_size}" unless (@ptr_size % @elem_size).zero?

            shape_arr = [@ptr_size / @elem_size]
            strides_arr = explicit_strides.nil? ? [@elem_size] : parse_non_neg_ints(explicit_strides, :strides)
          else
            raise ArgumentError, "shape must be provided when reinterpreting N-D buffer dtype"
          end
        elsif buffer.dtype != DType::BYTES && explicit_dtype.nil? && @ptr_size == @elem_size
          shape_arr = []
          strides_arr = explicit_strides.nil? ? [] : parse_non_neg_ints(explicit_strides, :strides)
        else
          raise ArgumentError, "buffer size #{@ptr_size} is smaller than element width #{@elem_size}" if @ptr_size < @elem_size
          raise ArgumentError, "buffer size #{@ptr_size} is not divisible by #{@elem_size}" unless (@ptr_size % @elem_size).zero?

          shape_arr = [@ptr_size / @elem_size]
          strides_arr = explicit_strides.nil? ? [@elem_size] : parse_non_neg_ints(explicit_strides, :strides)
        end
      else
        shape_arr = parse_non_neg_ints(explicit_shape, :shape)
        if explicit_strides.nil?
          strides_arr = default_strides(shape_arr)
        else
          strides_arr = parse_non_neg_ints(explicit_strides, :strides)
        end
      end

      if strides_arr.length != shape_arr.length
        raise ArgumentError, "strides length (#{strides_arr.length}) must match shape ndim (#{shape_arr.length})"
      end

      [shape_arr, strides_arr]
    end

    def parse_non_neg_ints(values, label)
      Array(values).map do |v|
        n = Integer(v)
        raise ArgumentError, "#{label} must be non-negative (got #{n})" if n < 0

        n
      end
    end

    def default_strides(shape_arr)
      n = shape_arr.length
      return [] if n == 0

      out = Array.new(n)
      stride = @elem_size
      d = n - 1
      while d >= 0
        out[d] = stride
        stride *= shape_arr[d]
        d -= 1
      end
      out
    end

    def validate_extent!
      return if @length == 0

      if @ndim == 0
        raise RangeError, "view extent #{@elem_size} exceeds buffer size #{@ptr_size}" if @elem_size > @ptr_size

        return
      end

      max_offset = 0
      d = 0
      while d < @ndim
        max_offset += (@shape[d] - 1) * @strides[d]
        d += 1
      end
      needed = max_offset + @elem_size
      raise RangeError, "view extent #{needed} exceeds buffer size #{@ptr_size}" if needed > @ptr_size
    end

    def compute_contiguous?
      return true if @length == 0 || @ndim == 0

      expected = @elem_size
      d = @ndim - 1
      while d >= 0
        dim = @shape[d]
        if dim > 1 && @strides[d] != expected
          return false
        end

        expected *= dim
        d -= 1
      end
      true
    end

    def coords_to_byte_offset(coords)
      unless coords.length == @ndim
        raise ArgumentError, "wrong number of coordinates (given #{coords.length}, expected #{@ndim})"
      end

      offset = 0
      d = 0
      while d < @ndim
        c = Integer(coords[d])
        dim = @shape[d]
        if c < 0 || c >= dim
          raise RangeError, "coordinate #{c} out of bounds for axis #{d} (0...#{dim})"
        end

        offset += c * @strides[d]
        d += 1
      end
      offset
    end

    def read_at_offset(offset)
      sc = TypedViewSupport.scratch
      TypedViewSupport::MEMCPY.call(sc.chunk_a_addr, @base_addr + offset, @elem_size)
      return sc.chunk_a.getbyte(0) if @dtype == :uint8

      sc.chunk_a.unpack1(@pack_format)
    end

    def write_at_offset(offset, val)
      sc = TypedViewSupport.scratch
      elem_buf = sc.elem_for(@elem_size)
      TypedViewSupport.encode_scalar_into(elem_buf, @dtype, val)
      @ptr[offset, @elem_size] = elem_buf
      val
    end
  end

  # Zero-hydration fixed-record view over a `Fiddle::Pointer`.
  # Reads and writes only the exact byte offset of the requested field.
  class StructView
    Field = Struct.new(:name, :type, :offset, :size, :pack_format, :unpack_format, keyword_init: true)

    SCALAR_FIELDS = {
      u64: { size: 8, pack_format: "Q<".freeze, align: 8 }.freeze,
      i64: { size: 8, pack_format: "q<".freeze, align: 8 }.freeze,
      f64: { size: 8, pack_format: "E".freeze, align: 8 }.freeze
    }.freeze
    private_constant :SCALAR_FIELDS

    attr_reader :pointer, :record_count, :record_size, :field_names, :schema

    def initialize(pointer, schema, record_count: nil, record_size: nil, align: false)
      ptr = resolve_pointer(pointer)
      raise ArgumentError, "pointer must not be null" if ptr.null?

      @pointer = ptr
      @is_fiddle_ptr = ptr.is_a?(Fiddle::Pointer)
      @base_addr = @is_fiddle_ptr ? ptr.to_i : 0
      @ptr_size = ptr.size

      fields_by_sym, fields_by_str, names, min_size = parse_schema(schema, align: align)
      @fields_by_sym = fields_by_sym.freeze
      @fields_by_str = fields_by_str.freeze
      @field_names = names.freeze
      @schema = @fields_by_sym

      if record_size.nil?
        @record_size = min_size
      else
        rsize = Integer(record_size)
        raise ArgumentError, "record_size (#{rsize}) smaller than schema extent (#{min_size})" if rsize < min_size

        @record_size = rsize
      end

      if record_count.nil?
        @record_count = @ptr_size / @record_size
      else
        rc = Integer(record_count)
        raise RangeError, "negative record_count #{rc}" if rc < 0
        if rc * @record_size > @ptr_size
          raise RangeError, "requested #{rc} records (#{rc * @record_size} bytes) exceed pointer size #{@ptr_size}"
        end

        @record_count = rc
      end

      TypedViewSupport.scratch
    end

    def offset_of(name)
      lookup_field!(name).offset
    end

    def field(index, name)
      idx = validate_index!(index)
      spec = lookup_field!(name)
      byte_offset = idx * @record_size + spec.offset

      if spec.type == :str
        raw = @pointer[byte_offset, spec.size]
        str = raw.unpack1(spec.unpack_format)
        str.force_encoding(Encoding::UTF_8)
        str.valid_encoding? ? str : str.force_encoding(Encoding::BINARY)
      elsif @is_fiddle_ptr
        sc = TypedViewSupport.scratch
        TypedViewSupport::MEMCPY.call(sc.chunk_a_addr, @base_addr + byte_offset, 8)
        sc.chunk_a.unpack1(spec.pack_format)
      else
        @pointer[byte_offset, 8].unpack1(spec.pack_format)
      end
    end

    def set_field(index, name, value)
      idx = validate_index!(index)
      spec = lookup_field!(name)
      byte_offset = idx * @record_size + spec.offset

      if spec.type == :str
        bytes = String(value).b
        if bytes.bytesize > spec.size
          raise RangeError, "string bytesize #{bytes.bytesize} exceeds field #{spec.name} size #{spec.size}"
        end

        @pointer[byte_offset, bytes.bytesize] = bytes if bytes.bytesize > 0
        pad = spec.size - bytes.bytesize
        if pad > 0
          if @is_fiddle_ptr
            TypedViewSupport::MEMSET.call(@base_addr + byte_offset + bytes.bytesize, 0, pad)
          else
            @pointer[byte_offset + bytes.bytesize, pad] = "\0".b * pad
          end
        end
      else
        elem_buf = TypedViewSupport.scratch.elem8
        TypedViewSupport.encode_scalar_into(elem_buf, spec.type, value)
        @pointer[byte_offset, 8] = elem_buf
      end

      value
    end

    def inspect
      "#<PolyDet::StructView record_size=#{@record_size} record_count=#{@record_count} fields=#{@field_names.inspect}>"
    end

    private

    def resolve_pointer(pointer)
      return pointer.pointer if pointer.is_a?(PolyDet::Buffer)

      if pointer.respond_to?(:to_i) && pointer.respond_to?(:size) &&
         pointer.respond_to?(:null?) && pointer.respond_to?(:[]) && pointer.respond_to?(:[]=)
        return pointer
      end

      raise TypeError, "expected Fiddle::Pointer or PolyDet::Buffer, got #{pointer.class}"
    end

    def validate_index!(index)
      idx = Integer(index)
      if idx < 0 || idx >= @record_count
        raise RangeError, "record index #{idx} out of bounds (0...#{@record_count})"
      end

      idx
    end

    def lookup_field!(name)
      spec = name.is_a?(Symbol) ? @fields_by_sym[name] : @fields_by_str[String(name)]
      raise ArgumentError, "unknown field: #{name.inspect}" if spec.nil?

      spec
    end

    def parse_schema(schema, align:)
      entries = normalize_schema_entries(schema)
      raise ArgumentError, "schema must define at least one field" if entries.empty?

      fields_by_sym = {}
      fields_by_str = {}
      names = []
      cursor = 0
      max_end = 0
      max_align = 1

      entries.each do |raw_name, raw_spec|
        sym = normalize_field_name(raw_name)
        raise ArgumentError, "duplicate field name: #{sym.inspect}" if fields_by_sym.key?(sym)

        type, size, explicit_offset, pack_fmt, unpack_fmt, field_align = parse_field_spec(raw_spec)
        max_align = field_align if field_align > max_align

        if explicit_offset.nil?
          offset = align ? align_up(cursor, field_align) : cursor
          cursor = offset + size
        else
          offset = explicit_offset
          end_off = offset + size
          cursor = end_off if end_off > cursor
        end

        field_end = offset + size
        max_end = field_end if field_end > max_end

        f = Field.new(
          name: sym,
          type: type,
          offset: offset,
          size: size,
          pack_format: pack_fmt,
          unpack_format: unpack_fmt
        ).freeze

        fields_by_sym[sym] = f
        fields_by_str[sym.to_s] = f
        names << sym
      end

      total = align ? align_up(max_end, max_align) : max_end
      raise ArgumentError, "record_size must be positive" if total <= 0

      [fields_by_sym, fields_by_str, names, total]
    end

    def normalize_schema_entries(schema)
      case schema
      when Hash
        schema.to_a
      when Array
        schema.map do |item|
          case item
          when Array
            raise ArgumentError, "invalid array field entry: #{item.inspect}" if item.length < 2 || item.length > 3

            if item.length == 2
              [item[0], item[1]]
            else
              [item[0], [item[1], item[2]]]
            end
          when Hash
            name = item[:name] || item["name"]
            raise ArgumentError, "hash field entry missing :name: #{item.inspect}" if name.nil?

            [name, item]
          else
            raise ArgumentError, "invalid schema entry: #{item.inspect}"
          end
        end
      else
        raise ArgumentError, "schema must be a Hash or Array, got #{schema.class}"
      end
    end

    def normalize_field_name(name)
      case name
      when Symbol then name
      when String
        raise ArgumentError, "field name must not be empty" if name.empty?

        name.to_sym
      else
        raise ArgumentError, "field name must be Symbol or String, got #{name.class}"
      end
    end

    def parse_field_spec(spec)
      explicit_offset = nil
      str_len = nil

      case spec
      when Symbol
        type = spec
      when Array
        raise ArgumentError, "invalid field spec array: #{spec.inspect}" if spec.empty? || spec.length > 2

        type = spec[0]
        str_len = spec[1] if spec.length == 2
      when Hash
        type = spec[:type] || spec["type"]
        str_len = spec[:size] || spec["size"] || spec[:length] || spec["length"] || spec[:bytes] || spec["bytes"]
        off_val = spec[:offset] || spec["offset"]
        unless off_val.nil?
          explicit_offset = Integer(off_val)
          raise ArgumentError, "field offset must be non-negative (got #{explicit_offset})" if explicit_offset < 0
        end
      else
        raise ArgumentError, "invalid field spec: #{spec.inspect}"
      end

      unless type.is_a?(Symbol)
        type = type.is_a?(String) ? type.to_sym : raise(ArgumentError, "invalid field type: #{type.inspect}")
      end

      if type == :str
        raise ArgumentError, ":str field requires a positive byte length" if str_len.nil?

        len = Integer(str_len)
        raise ArgumentError, ":str length must be positive (got #{len})" if len <= 0

        unpack_fmt = "Z#{len}".freeze
        return [:str, len, explicit_offset, unpack_fmt, unpack_fmt, 1]
      end

      scalar = SCALAR_FIELDS[type]
      raise ArgumentError, "unsupported StructView field type: #{type.inspect}" if scalar.nil?
      raise ArgumentError, "unexpected length parameter for #{type}" unless str_len.nil?

      [type, scalar[:size], explicit_offset, scalar[:pack_format], scalar[:pack_format], scalar[:align]]
    end

    def align_up(value, align)
      rem = value % align
      rem == 0 ? value : value + (align - rem)
    end
  end
end

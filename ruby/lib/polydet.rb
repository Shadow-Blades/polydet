# frozen_string_literal: true

require "fiddle"
require "fiddle/import"
require_relative "polydet/version"

# Ruby 3.0.2 Fiddle binding for the PolyDet deterministic shared-memory arena and
# causal trace runtime (`include/polydet.h`).
module PolyDet
  MAGIC = 0x50444554
  TRACE_MAGIC = 0x50445452
  ABI_VERSION = 1
  MAX_DIMS = 4
  TAG_LEN = 32
  MAX_ACTORS = 64
  MAX_SLOTS = 4096
  MIN_RING_CAP = 64
  CRC_PAGE_SIZE = 4096
  FAST_RING_MAGIC = 0x50444652
  FAST_RING_MIN_CAP = 16

  # C `pd_status_t` status codes.
  module Status
    OK = 0
    ERR_INVALID = -1
    ERR_NOMEM = -2
    ERR_NOENT = -3
    ERR_EXISTS = -4
    ERR_BUSY = -5
    ERR_EMPTY = -6
    ERR_CORRUPT = -7
    ERR_CAUSAL = -8
    ERR_STALE_GEN = -9
    ERR_IO = -10
    ERR_OVERFLOW = -11
  end

  # C `pd_dtype_t` element types.
  module DType
    BYTES = 0
    UINT8 = 1
    INT32 = 2
    INT64 = 3
    FLOAT32 = 4
    FLOAT64 = 5

    SYMBOL_MAP = {
      bytes: BYTES,
      uint8: UINT8,
      int32: INT32,
      int64: INT64,
      float32: FLOAT32,
      float64: FLOAT64
    }.freeze

    NAME_MAP = SYMBOL_MAP.invert.freeze

    BYTE_SIZES = {
      BYTES => 1,
      UINT8 => 1,
      INT32 => 4,
      INT64 => 8,
      FLOAT32 => 4,
      FLOAT64 => 8
    }.freeze

    # Resolves a DType constant or symbol to its C enum integer.
    def self.resolve(dtype)
      return SYMBOL_MAP.fetch(dtype) if dtype.is_a?(Symbol) && SYMBOL_MAP.key?(dtype)

      val = Integer(dtype)
      raise ArgumentError, "unknown dtype: #{dtype.inspect}" unless BYTE_SIZES.key?(val)

      val
    end

    # Returns the element byte width for a resolved or symbolic dtype.
    def self.byte_size(dtype)
      BYTE_SIZES.fetch(resolve(dtype))
    end

    # Returns the symbolic name for a dtype integer, or nil if unknown.
    def self.name_of(dtype)
      NAME_MAP[dtype]
    end
  end

  # C `pd_runtime_t` identifiers.
  module Runtime
    C = 1
    PYTHON = 2
    RUBY = 3
    GO = 4
    R = 5

    SYMBOL_MAP = {
      c: C,
      python: PYTHON,
      ruby: RUBY,
      go: GO,
      r: R
    }.freeze

    NAME_MAP = SYMBOL_MAP.invert.freeze

    # Resolves a Runtime constant or symbol to its C enum integer.
    def self.resolve(runtime)
      return SYMBOL_MAP.fetch(runtime) if runtime.is_a?(Symbol) && SYMBOL_MAP.key?(runtime)

      val = Integer(runtime)
      raise ArgumentError, "unknown runtime: #{runtime.inspect}" unless NAME_MAP.key?(val)

      val
    end

    # Returns the symbolic name for a runtime integer, or nil if unknown.
    def self.name_of(runtime)
      NAME_MAP[runtime]
    end
  end

  # C `pd_op_t` event operation codes.
  module Op
    ARENA_INIT = 1
    BUF_ALLOC = 2
    BUF_PUBLISH = 3
    BUF_CONSUME = 4
    BUF_RELEASE = 5
    CUSTOM = 6
    CHECKPOINT = 7

    SYMBOL_MAP = {
      arena_init: ARENA_INIT,
      buf_alloc: BUF_ALLOC,
      buf_publish: BUF_PUBLISH,
      buf_consume: BUF_CONSUME,
      buf_release: BUF_RELEASE,
      custom: CUSTOM,
      checkpoint: CHECKPOINT
    }.freeze

    NAME_MAP = SYMBOL_MAP.invert.freeze

    # Resolves an Op constant or symbol to its C enum integer.
    def self.resolve(op)
      return SYMBOL_MAP.fetch(op) if op.is_a?(Symbol) && SYMBOL_MAP.key?(op)

      val = Integer(op)
      raise ArgumentError, "unknown op: #{op.inspect}" unless NAME_MAP.key?(val)

      val
    end

    # Returns the symbolic name for an op integer, or nil if unknown.
    def self.name_of(op)
      NAME_MAP[op]
    end
  end

  # C `pd_slot_state_t` slot lifecycle states.
  module SlotState
    FREE = 0
    ALLOCATED = 1
    PUBLISHED = 2

    NAME_MAP = {
      FREE => :free,
      ALLOCATED => :allocated,
      PUBLISHED => :published
    }.freeze

    # Returns the symbolic name for a slot state integer, or nil if unknown.
    def self.name_of(state)
      NAME_MAP[state]
    end
  end

  # Mirror C macro/enum names on PolyDet for direct cross-language reference.
  PD_MAGIC = MAGIC
  PD_TRACE_MAGIC = TRACE_MAGIC
  PD_ABI_VERSION = ABI_VERSION
  PD_MAX_DIMS = MAX_DIMS
  PD_TAG_LEN = TAG_LEN
  PD_MAX_ACTORS = MAX_ACTORS
  PD_MAX_SLOTS = MAX_SLOTS
  PD_MIN_RING_CAP = MIN_RING_CAP
  PD_CRC_PAGE_SIZE = CRC_PAGE_SIZE
  PD_FAST_RING_MAGIC = FAST_RING_MAGIC
  PD_FAST_RING_MIN_CAP = FAST_RING_MIN_CAP

  PD_OK = Status::OK
  PD_ERR_INVALID = Status::ERR_INVALID
  PD_ERR_NOMEM = Status::ERR_NOMEM
  PD_ERR_NOENT = Status::ERR_NOENT
  PD_ERR_EXISTS = Status::ERR_EXISTS
  PD_ERR_BUSY = Status::ERR_BUSY
  PD_ERR_EMPTY = Status::ERR_EMPTY
  PD_ERR_CORRUPT = Status::ERR_CORRUPT
  PD_ERR_CAUSAL = Status::ERR_CAUSAL
  PD_ERR_STALE_GEN = Status::ERR_STALE_GEN
  PD_ERR_IO = Status::ERR_IO
  PD_ERR_OVERFLOW = Status::ERR_OVERFLOW

  PD_DTYPE_BYTES = DType::BYTES
  PD_DTYPE_UINT8 = DType::UINT8
  PD_DTYPE_INT32 = DType::INT32
  PD_DTYPE_INT64 = DType::INT64
  PD_DTYPE_FLOAT32 = DType::FLOAT32
  PD_DTYPE_FLOAT64 = DType::FLOAT64

  PD_RUNTIME_C = Runtime::C
  PD_RUNTIME_PYTHON = Runtime::PYTHON
  PD_RUNTIME_RUBY = Runtime::RUBY
  PD_RUNTIME_GO = Runtime::GO
  PD_RUNTIME_R = Runtime::R

  PD_OP_ARENA_INIT = Op::ARENA_INIT
  PD_OP_BUF_ALLOC = Op::BUF_ALLOC
  PD_OP_BUF_PUBLISH = Op::BUF_PUBLISH
  PD_OP_BUF_CONSUME = Op::BUF_CONSUME
  PD_OP_BUF_RELEASE = Op::BUF_RELEASE
  PD_OP_CUSTOM = Op::CUSTOM
  PD_OP_CHECKPOINT = Op::CHECKPOINT

  PD_SLOT_FREE = SlotState::FREE
  PD_SLOT_ALLOCATED = SlotState::ALLOCATED
  PD_SLOT_PUBLISHED = SlotState::PUBLISHED

  # Base exception for all PolyDet native or lifecycle errors.
  class Error < StandardError
    attr_reader :status, :report

    alias code status

    def initialize(message = nil, status = nil, report: nil)
      @status = status
      @report = report
      super(message)
    end
  end

  class InvalidError < Error; end
  class NoMemError < Error; end
  class NotFoundError < Error; end
  class ExistsError < Error; end
  class BusyError < Error; end
  class EmptyError < Error; end
  class CorruptDataError < Error; end
  class CausalError < Error; end
  class StaleGenerationError < Error; end
  class IoError < Error; end
  class OverflowError < Error; end

  STATUS_EXCEPTION_MAP = {
    Status::ERR_INVALID => InvalidError,
    Status::ERR_NOMEM => NoMemError,
    Status::ERR_NOENT => NotFoundError,
    Status::ERR_EXISTS => ExistsError,
    Status::ERR_BUSY => BusyError,
    Status::ERR_EMPTY => EmptyError,
    Status::ERR_CORRUPT => CorruptDataError,
    Status::ERR_CAUSAL => CausalError,
    Status::ERR_STALE_GEN => StaleGenerationError,
    Status::ERR_IO => IoError,
    Status::ERR_OVERFLOW => OverflowError
  }.freeze

  # Low-level Fiddle bindings matching `include/polydet.h` byte-for-byte.
  module Native
    extend Fiddle::Importer

    UINT32_MAX = (1 << 32) - 1
    UINT64_MAX = (1 << 64) - 1
    INT32_MIN = -(1 << 31)
    INT32_MAX = (1 << 31) - 1
    INT64_MIN = -(1 << 63)
    INT64_MAX = (1 << 63) - 1
    DEFAULT_LIB_PATH = File.expand_path("../../build/libpolydet.so", __dir__).freeze

    @load_mutex = Mutex.new
    @loaded = false
    @loaded_path = nil

    # 112 bytes: matches `pd_buf_desc_t` in include/polydet.h
    BufDescStruct = struct([
      "uint32_t slot_id",
      "uint32_t generation",
      "uint32_t state",
      "uint32_t refcount",
      "uint32_t dtype",
      "uint32_t ndim",
      "uint32_t owner_actor_id",
      "uint32_t crc32c",
      "uint64_t offset",
      "uint64_t size",
      "int64_t shape[4]",
      "int64_t strides[4]"
    ])

    # 128 bytes: matches `pd_event_t` in include/polydet.h
    EventStruct = struct([
      "uint64_t seq",
      "uint64_t lamport_ts",
      "uint64_t prev_causal_seq",
      "uint64_t meta[2]",
      "uint32_t actor_id",
      "uint32_t runtime",
      "uint32_t op",
      "uint32_t slot_id",
      "uint32_t generation",
      "uint32_t payload_crc32c",
      "uint64_t payload_bytes",
      "char tag[32]",
      "uint64_t state_hash",
      "uint8_t reserved[16]"
    ])

    # 80 bytes: matches `pd_arena_stats_t` in include/polydet.h
    StatsStruct = struct([
      "uint64_t arena_bytes",
      "uint64_t data_capacity",
      "uint64_t data_used",
      "uint64_t free_bytes",
      "uint32_t total_slots",
      "uint32_t active_slots",
      "uint32_t ring_capacity",
      "uint32_t reserved",
      "uint64_t total_events",
      "uint64_t current_lamport_ts",
      "uint64_t seed",
      "uint64_t state_hash"
    ])

    # 168 bytes: matches `pd_verify_report_t` in include/polydet.h
    VerifyReportStruct = struct([
      "uint64_t event_count",
      "uint64_t causal_edges_checked",
      "uint64_t buffers_checked",
      "uint64_t final_state_hash",
      "int32_t status",
      "uint32_t first_bad_index",
      "char message[128]"
    ])

    # 24 bytes: matches `pd_fast_msg_t` in include/polydet_notify.h
    FastMsgStruct = struct([
      "uint32_t slot_id",
      "uint32_t generation",
      "uint64_t seq",
      "uint64_t meta"
    ])

    class << self
      attr_reader :loaded_path

      def loaded?
        @loaded
      end

      def candidate_library_path
        env_path = ENV["POLYDET_LIB"]
        return env_path if env_path && !env_path.empty?

        DEFAULT_LIB_PATH
      end

      def ensure_loaded!
        return @loaded_path if @loaded

        load!
      end

      def load!(explicit_path = nil)
        @load_mutex.synchronize do
          return @loaded_path if @loaded && explicit_path.nil?

          path = explicit_path || candidate_library_path
          if explicit_path.nil? && (ENV["POLYDET_LIB"].nil? || ENV["POLYDET_LIB"].empty?) && !File.exist?(path)
            raise PolyDet::Error, "PolyDet shared library not found; searched ENV['POLYDET_LIB'] and #{DEFAULT_LIB_PATH}"
          end

          begin
            dlload(path)
          rescue Fiddle::DLError => e
            raise PolyDet::Error, "Failed to load PolyDet shared library '#{path}': #{e.message}"
          end

          bind_externs!
          @loaded = true
          @loaded_path = path
        end
      end

      def bind_externs!
        # Lifecycle
        extern "pd_arena_t* pd_arena_create(const char* name, uint64_t arena_bytes, uint32_t ring_capacity, uint64_t seed, int32_t* out_err)"
        extern "pd_arena_t* pd_arena_open(const char* name, int32_t* out_err)"
        extern "void pd_arena_close(pd_arena_t* arena)"
        extern "int32_t pd_arena_unlink(const char* name)"
        extern "int32_t pd_arena_register_actor(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime)"
        extern "int32_t pd_arena_stats(pd_arena_t* arena, pd_arena_stats_t* out_stats)"
        extern "int32_t pd_arena_verify_heap(pd_arena_t* arena)"

        # Zero-copy buffer management
        extern "int32_t pd_buf_alloc(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime, uint64_t size, uint32_t dtype, uint32_t ndim, const int64_t* shape, const int64_t* strides, uint32_t* out_slot_id, uint32_t* out_generation)"
        extern "void* pd_buf_data_ptr(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen, uint64_t* out_size)"
        extern "int32_t pd_buf_info(pd_arena_t* arena, uint32_t slot_id, pd_buf_desc_t* out_desc)"
        extern "int32_t pd_buf_acquire(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen)"
        extern "int32_t pd_buf_release(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime, uint32_t slot_id, uint32_t expected_gen, uint64_t prev_causal_seq, uint64_t* out_seq)"

        # Causal messaging & deterministic event log
        extern "int32_t pd_publish(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime, uint32_t slot_id, uint32_t expected_gen, uint64_t prev_causal_seq, const char* tag, const uint64_t meta[2], uint64_t* out_seq, uint64_t* out_lamport_ts)"
        extern "int32_t pd_consume_next(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime, uint64_t* cursor_seq, pd_event_t* out_event)"
        extern "int32_t pd_verify_buf_crc(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen, uint32_t expected_crc)"
        extern "int32_t pd_log_event(pd_arena_t* arena, uint32_t actor_id, uint32_t runtime, uint32_t op, uint32_t slot_id, uint32_t expected_gen, uint64_t prev_causal_seq, const char* tag, const uint64_t meta[2], uint64_t* out_seq, uint64_t* out_lamport_ts)"
        extern "uint64_t pd_event_count(pd_arena_t* arena)"
        extern "int32_t pd_read_event(pd_arena_t* arena, uint64_t seq, pd_event_t* out_event)"

        # Trace export, deterministic replay, and utilities
        extern "int32_t pd_trace_export(pd_arena_t* arena, const char* path)"
        extern "int32_t pd_trace_verify_arena(pd_arena_t* arena, pd_verify_report_t* out_report)"
        extern "int32_t pd_trace_verify_file(const char* path, pd_verify_report_t* out_report)"
        extern "int32_t pd_trace_replay_file(const char* path, uint64_t* out_replayed_events, uint64_t* out_final_state_hash, pd_verify_report_t* out_report)"
        extern "uint32_t pd_crc32c(const void* data, uint64_t len)"
        extern "uint64_t pd_prng_next(uint64_t* state)"
        extern "const char* pd_strerror(int32_t err)"

        # Fast SIMD/PCLMUL CRC32C and 4 KiB page-granular CRC tracking
        extern "uint32_t pd_crc32c_fast(const void* data, uint64_t len)"
        extern "uint64_t pd_page_crc_count(uint64_t len)"
        extern "int32_t pd_page_crc_compute(const void* data, uint64_t len, uint32_t* out_page_crcs, uint64_t max_pages, uint32_t* out_root_crc)"
        extern "int32_t pd_page_crc_update_range(const void* data, uint64_t len, uint64_t dirty_off, uint64_t dirty_len, uint32_t* page_crcs, uint64_t max_pages, uint32_t* out_root_crc)"
        extern "int32_t pd_page_crc_verify(const void* data, uint64_t len, const uint32_t* expected_page_crcs, uint64_t max_pages, uint64_t* out_first_bad_page)"

        # Wait-free cache-line-aligned SPSC ring and eventfd notifier
        extern "uint64_t pd_fast_ring_bytes(uint32_t capacity)"
        extern "pd_fast_ring_t* pd_fast_ring_init(void* mem, uint64_t bytes, uint32_t capacity)"
        extern "pd_fast_ring_t* pd_fast_ring_attach(void* mem, uint64_t bytes)"
        extern "int32_t pd_fast_ring_push(pd_fast_ring_t* ring, const pd_fast_msg_t* msg)"
        extern "int32_t pd_fast_ring_pop(pd_fast_ring_t* ring, pd_fast_msg_t* out_msg)"
        extern "pd_notifier_t* pd_notifier_create(void)"
        extern "pd_notifier_t* pd_notifier_from_fd(int fd)"
        extern "int pd_notifier_fd(const pd_notifier_t* notifier)"
        extern "int32_t pd_notifier_wake(pd_notifier_t* notifier, pd_fast_ring_t* ring)"
        extern "int32_t pd_notifier_wait(pd_notifier_t* notifier, pd_fast_ring_t* ring, int timeout_ms)"
        extern "void pd_notifier_close(pd_notifier_t* notifier)"
      end

      def strerror(status)
        ensure_loaded!
        ptr = pd_strerror(Integer(status))
        return "status #{status}" if ptr.nil? || ptr.null?

        ptr.to_s
      end

      def check_status!(status, context = nil, report: nil)
        return status if status == Status::OK

        klass = STATUS_EXCEPTION_MAP.fetch(status, Error)
        detail = report && !report.message.empty? ? report.message : strerror(status)
        msg = context ? "#{context}: #{detail} (status=#{status})" : "#{detail} (status=#{status})"
        raise klass.new(msg, status, report: report)
      end

      def validate_u32!(value, name)
        v = Integer(value)
        raise ArgumentError, "#{name} out of uint32 range: #{v}" if v < 0 || v > UINT32_MAX

        v
      end

      def validate_u64!(value, name)
        v = Integer(value)
        raise ArgumentError, "#{name} out of uint64 range: #{v}" if v < 0 || v > UINT64_MAX

        v
      end

      def validate_i32!(value, name)
        v = Integer(value)
        raise ArgumentError, "#{name} out of int32 range: #{v}" if v < INT32_MIN || v > INT32_MAX

        v
      end

      def validate_i64!(value, name)
        v = Integer(value)
        raise ArgumentError, "#{name} out of int64 range: #{v}" if v < INT64_MIN || v > INT64_MAX

        v
      end

      def validate_live_desc!(desc, slot_id, generation)
        if desc.state == SlotState::FREE || desc.generation != generation
          raise StaleGenerationError.new(
            "stale or released buffer (slot=#{slot_id}, expected_gen=#{generation}, actual_gen=#{desc.generation})",
            Status::ERR_STALE_GEN
          )
        end

        desc
      end

      def validate_c_string!(value, name, allow_nil: false)
        return nil if allow_nil && value.nil?

        str = value.is_a?(Symbol) ? value.to_s : String(value)
        raise ArgumentError, "#{name} must not contain NUL bytes" if str.include?("\0")

        str
      end

      def extract_causal_seq(value)
        return 0 if value.nil?
        return validate_u64!(value.seq, :prev_causal_seq) if value.respond_to?(:seq)

        validate_u64!(value, :prev_causal_seq)
      end

      def decode_c_string(ptr, offset, max_len)
        raw = ptr[offset, max_len].unpack1("Z#{max_len}")
        utf8 = raw.dup
        utf8.force_encoding(Encoding::UTF_8)
        utf8.valid_encoding? ? utf8 : raw
      end

      def with_i32_out
        Fiddle::Pointer.malloc(4, Fiddle::RUBY_FREE) do |ptr|
          yield ptr
          ptr[0, 4].unpack1("l<")
        end
      end

      def with_u64_out
        Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE) do |ptr|
          yield ptr
          ptr[0, 8].unpack1("Q<")
        end
      end

      def with_two_u32_out
        Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE) do |ptr|
          yield ptr, ptr + 4
          ptr[0, 8].unpack("L<2")
        end
      end

      def with_two_u64_out
        Fiddle::Pointer.malloc(16, Fiddle::RUBY_FREE) do |ptr|
          yield ptr, ptr + 8
          ptr[0, 16].unpack("Q<2")
        end
      end

      def with_optional_meta(meta)
        return yield(nil) if meta.nil?

        unless meta.is_a?(Array) && meta.length == 2
          raise ArgumentError, "meta must be a 2-element Array of integers or nil"
        end

        m0 = validate_u64!(meta[0], "meta[0]")
        m1 = validate_u64!(meta[1], "meta[1]")
        Fiddle::Pointer.malloc(16, Fiddle::RUBY_FREE) do |ptr|
          ptr[0, 16] = [m0, m1].pack("Q<2")
          yield ptr
        end
      end

      def with_optional_i64_array(values)
        return yield(nil) if values.nil? || values.empty?

        packed = values.map { |v| validate_i64!(v, :i64) }.pack("q<*")
        Fiddle::Pointer.malloc(packed.bytesize, Fiddle::RUBY_FREE) do |ptr|
          ptr[0, packed.bytesize] = packed
          yield ptr
        end
      end
    end
  end

  # Immutable snapshot of C `pd_buf_desc_t`.
  class BufferDesc
    attr_reader :slot_id, :generation, :state, :refcount, :dtype, :ndim,
                :owner_actor_id, :crc32c, :offset, :size, :shape, :strides

    def self.from_struct(st)
      ptr = st.to_ptr
      ndim = st.ndim
      shape_all = ptr[48, 32].unpack("q<4")
      strides_all = ptr[80, 32].unpack("q<4")
      count = ndim <= MAX_DIMS ? ndim : MAX_DIMS
      new(
        slot_id: st.slot_id,
        generation: st.generation,
        state: st.state,
        refcount: st.refcount,
        dtype: st.dtype,
        ndim: ndim,
        owner_actor_id: st.owner_actor_id,
        crc32c: st.crc32c,
        offset: st.offset,
        size: st.size,
        shape: shape_all.first(count).freeze,
        strides: strides_all.first(count).freeze
      )
    end

    def initialize(slot_id:, generation:, state:, refcount:, dtype:, ndim:,
                   owner_actor_id:, crc32c:, offset:, size:, shape:, strides:)
      @slot_id = slot_id
      @generation = generation
      @state = state
      @refcount = refcount
      @dtype = dtype
      @ndim = ndim
      @owner_actor_id = owner_actor_id
      @crc32c = crc32c
      @offset = offset
      @size = size
      @shape = shape.dup.freeze
      @strides = strides.dup.freeze
      freeze
    end

    def state_name
      SlotState.name_of(@state)
    end

    def dtype_name
      DType.name_of(@dtype)
    end

    def to_h
      {
        slot_id: @slot_id,
        generation: @generation,
        state: @state,
        refcount: @refcount,
        dtype: @dtype,
        ndim: @ndim,
        owner_actor_id: @owner_actor_id,
        crc32c: @crc32c,
        offset: @offset,
        size: @size,
        shape: @shape,
        strides: @strides
      }
    end

    def ==(other)
      other.is_a?(BufferDesc) && to_h == other.to_h
    end
  end

  # Immutable snapshot of C `pd_event_t`.
  class Event
    attr_reader :seq, :lamport_ts, :prev_causal_seq, :meta, :actor_id, :runtime,
                :op, :slot_id, :generation, :payload_crc32c, :payload_bytes,
                :tag, :state_hash, :reserved, :next_cursor

    def self.from_struct(st, next_cursor: nil)
      ptr = st.to_ptr
      new(
        seq: st.seq,
        lamport_ts: st.lamport_ts,
        prev_causal_seq: st.prev_causal_seq,
        meta: ptr[24, 16].unpack("Q<2").freeze,
        actor_id: st.actor_id,
        runtime: st.runtime,
        op: st.op,
        slot_id: st.slot_id,
        generation: st.generation,
        payload_crc32c: st.payload_crc32c,
        payload_bytes: st.payload_bytes,
        tag: Native.decode_c_string(ptr, 72, TAG_LEN),
        state_hash: st.state_hash,
        reserved: ptr[112, 16].unpack("C16").freeze,
        next_cursor: next_cursor || (st.seq + 1)
      )
    end

    def initialize(seq:, lamport_ts:, prev_causal_seq:, meta:, actor_id:, runtime:,
                   op:, slot_id:, generation:, payload_crc32c:, payload_bytes:,
                   tag:, state_hash:, reserved:, next_cursor: nil)
      @seq = seq
      @lamport_ts = lamport_ts
      @prev_causal_seq = prev_causal_seq
      @meta = meta.dup.freeze
      @actor_id = actor_id
      @runtime = runtime
      @op = op
      @slot_id = slot_id
      @generation = generation
      @payload_crc32c = payload_crc32c
      @payload_bytes = payload_bytes
      @tag = tag.dup.freeze
      @state_hash = state_hash
      @reserved = reserved.dup.freeze
      @next_cursor = next_cursor || (seq + 1)
      freeze
    end

    def runtime_name
      Runtime.name_of(@runtime)
    end

    def op_name
      Op.name_of(@op)
    end

    def to_h
      {
        seq: @seq,
        lamport_ts: @lamport_ts,
        prev_causal_seq: @prev_causal_seq,
        meta: @meta,
        actor_id: @actor_id,
        runtime: @runtime,
        op: @op,
        slot_id: @slot_id,
        generation: @generation,
        payload_crc32c: @payload_crc32c,
        payload_bytes: @payload_bytes,
        tag: @tag,
        state_hash: @state_hash,
        reserved: @reserved
      }
    end

    def ==(other)
      other.is_a?(Event) && to_h == other.to_h
    end
  end

  # Immutable snapshot of C `pd_arena_stats_t`.
  class Stats
    attr_reader :arena_bytes, :data_capacity, :data_used, :free_bytes,
                :total_slots, :active_slots, :ring_capacity, :reserved,
                :total_events, :current_lamport_ts, :seed, :state_hash

    def self.from_struct(st)
      new(
        arena_bytes: st.arena_bytes,
        data_capacity: st.data_capacity,
        data_used: st.data_used,
        free_bytes: st.free_bytes,
        total_slots: st.total_slots,
        active_slots: st.active_slots,
        ring_capacity: st.ring_capacity,
        reserved: st.reserved,
        total_events: st.total_events,
        current_lamport_ts: st.current_lamport_ts,
        seed: st.seed,
        state_hash: st.state_hash
      )
    end

    def initialize(arena_bytes:, data_capacity:, data_used:, free_bytes:,
                   total_slots:, active_slots:, ring_capacity:, reserved:,
                   total_events:, current_lamport_ts:, seed:, state_hash:)
      @arena_bytes = arena_bytes
      @data_capacity = data_capacity
      @data_used = data_used
      @free_bytes = free_bytes
      @total_slots = total_slots
      @active_slots = active_slots
      @ring_capacity = ring_capacity
      @reserved = reserved
      @total_events = total_events
      @current_lamport_ts = current_lamport_ts
      @seed = seed
      @state_hash = state_hash
      freeze
    end

    def to_h
      {
        arena_bytes: @arena_bytes,
        data_capacity: @data_capacity,
        data_used: @data_used,
        free_bytes: @free_bytes,
        total_slots: @total_slots,
        active_slots: @active_slots,
        ring_capacity: @ring_capacity,
        reserved: @reserved,
        total_events: @total_events,
        current_lamport_ts: @current_lamport_ts,
        seed: @seed,
        state_hash: @state_hash
      }
    end

    def ==(other)
      other.is_a?(Stats) && to_h == other.to_h
    end
  end

  # Immutable snapshot of C `pd_verify_report_t`.
  class VerifyReport
    attr_reader :event_count, :causal_edges_checked, :buffers_checked,
                :final_state_hash, :status, :first_bad_index, :message

    def self.from_struct(st)
      ptr = st.to_ptr
      new(
        event_count: st.event_count,
        causal_edges_checked: st.causal_edges_checked,
        buffers_checked: st.buffers_checked,
        final_state_hash: st.final_state_hash,
        status: st.status,
        first_bad_index: st.first_bad_index,
        message: Native.decode_c_string(ptr, 40, 128)
      )
    end

    def initialize(event_count:, causal_edges_checked:, buffers_checked:,
                   final_state_hash:, status:, first_bad_index:, message:)
      @event_count = event_count
      @causal_edges_checked = causal_edges_checked
      @buffers_checked = buffers_checked
      @final_state_hash = final_state_hash
      @status = status
      @first_bad_index = first_bad_index
      @message = message.dup.freeze
      freeze
    end

    def ok?
      @status == Status::OK
    end

    def to_h
      {
        event_count: @event_count,
        causal_edges_checked: @causal_edges_checked,
        buffers_checked: @buffers_checked,
        final_state_hash: @final_state_hash,
        status: @status,
        first_bad_index: @first_bad_index,
        message: @message
      }
    end

    def ==(other)
      other.is_a?(VerifyReport) && to_h == other.to_h
    end
  end

  # Result returned by `Arena#publish` and `Arena#log_event`.
  class PublishReceipt
    attr_reader :seq, :lamport_ts

    def initialize(seq, lamport_ts)
      @seq = seq
      @lamport_ts = lamport_ts
      freeze
    end

    def to_i
      @seq
    end

    def to_a
      [@seq, @lamport_ts]
    end

    def to_h
      { seq: @seq, lamport_ts: @lamport_ts }
    end

    def ==(other)
      other.is_a?(PublishReceipt) && @seq == other.seq && @lamport_ts == other.lamport_ts
    end
  end

  # Result returned by `PolyDet.replay_trace_file` and `PolyDet::Replayer#replay`.
  class ReplayResult
    attr_reader :replayed_events, :final_state_hash, :report

    def initialize(replayed_events:, final_state_hash:, report:)
      @replayed_events = replayed_events
      @final_state_hash = final_state_hash
      @report = report
      freeze
    end

    def status
      @report.status
    end

    def ok?
      @report.ok?
    end

    def event_count
      @report.event_count
    end

    def causal_edges_checked
      @report.causal_edges_checked
    end

    def buffers_checked
      @report.buffers_checked
    end

    def first_bad_index
      @report.first_bad_index
    end

    def message
      @report.message
    end

    def to_h
      {
        replayed_events: @replayed_events,
        final_state_hash: @final_state_hash,
        report: @report.to_h
      }
    end

    def ==(other)
      other.is_a?(ReplayResult) &&
        @replayed_events == other.replayed_events &&
        @final_state_hash == other.final_state_hash &&
        @report == other.report
    end
  end

  # Mutable cursor wrapper for `Arena#consume_next`.
  class Cursor
    attr_accessor :seq

    def initialize(seq = 0)
      @seq = Native.validate_u64!(seq, :cursor_seq)
    end

    def to_i
      @seq
    end
  end

  # Deterministic SplitMix/xorshift PRNG backed by `pd_prng_next`.
  class Prng
    attr_reader :state

    def initialize(seed = 1)
      @state = Native.validate_u64!(seed, :seed)
    end

    def next_u64
      val, @state = PolyDet.prng_next(@state)
      val
    end
    alias next next_u64
  end

  # Zero-copy handle to a generational shared-memory buffer inside `PolyDet::Arena`.
  class Buffer
    attr_reader :arena, :slot_id, :generation, :actor_id, :runtime,
                :dtype, :shape, :strides, :size

    def initialize(arena:, slot_id:, generation:, size:, actor_id: 0,
                   runtime: Runtime::RUBY, dtype: DType::BYTES,
                   shape: [].freeze, strides: [].freeze)
      @arena = arena
      @slot_id = slot_id
      @generation = generation
      @size = size
      @actor_id = actor_id
      @runtime = runtime
      @dtype = dtype
      @shape = shape.dup.freeze
      @strides = strides.dup.freeze
    end

    # Returns a direct zero-copy `Fiddle::Pointer` pointing into the mmap payload
    # (retaining an arena lease until the returned pointer is garbage-collected).
    def pointer
      @arena.data_pointer(@slot_id, @generation)
    end
    alias data_ptr pointer

    # Reads current `BufferDesc` metadata for this slot from C.
    def info
      @arena.buffer_info(@slot_id)
    end

    # Refreshes cached metadata from C and checks generation validity.
    def refresh!
      desc = Native.validate_live_desc!(info, @slot_id, @generation)
      @dtype = desc.dtype
      @size = desc.size
      @shape = desc.shape
      @strides = desc.strides
      @actor_id = desc.owner_actor_id
      desc
    end

    def crc32c
      info.crc32c
    end

    # Computes live CRC32C directly over the mmap bytes without Ruby copy.
    def compute_crc32c
      @arena.with_data_pointer(@slot_id, @generation) do |ptr|
        PolyDet.crc32c(ptr, ptr.size)
      end
    end

    def verify_crc(expected_crc = nil)
      @arena.verify_crc(@slot_id, @generation, expected_crc)
    end

    def acquire
      @arena.acquire(@slot_id, @generation)
      self
    end

    def release(actor_id: @actor_id, runtime: @runtime, prev_causal_seq: 0)
      @arena.release(@slot_id, @generation, actor_id: actor_id, runtime: runtime, prev_causal_seq: prev_causal_seq)
    end

    def publish(actor_id: @actor_id, runtime: @runtime, prev_causal_seq: 0, tag: nil, meta: nil)
      @arena.publish(
        @slot_id,
        @generation,
        actor_id: actor_id,
        runtime: runtime,
        prev_causal_seq: prev_causal_seq,
        tag: tag,
        meta: meta
      )
    end

    # Copies a byte slice from the underlying `Fiddle::Pointer` into a Ruby binary `String`.
    # Use `#pointer` for direct zero-copy mmap access without allocating a Ruby `String`.
    def read_bytes(offset = 0, length = nil)
      off = Integer(offset)
      raise RangeError, "negative offset #{off}" if off < 0

      @arena.with_data_pointer(@slot_id, @generation) do |ptr|
        total = ptr.size
        raise RangeError, "offset #{off} exceeds buffer size #{total}" if off > total

        len = length.nil? ? (total - off) : Integer(length)
        raise RangeError, "negative length #{len}" if len < 0
        raise RangeError, "read [#{off}, #{off + len}) exceeds buffer size #{total}" if off + len > total
        return "".b if len == 0

        ptr[off, len]
      end
    end

    # Copies bytes from a Ruby `String` into the underlying `Fiddle::Pointer`.
    # Use `#pointer` for direct zero-copy mmap writes.
    def write_bytes(data, offset = 0)
      bytes = String(data).b
      off = Integer(offset)
      raise RangeError, "negative offset #{off}" if off < 0

      @arena.with_data_pointer(@slot_id, @generation) do |ptr|
        total = ptr.size
        raise RangeError, "write [#{off}, #{off + bytes.bytesize}) exceeds buffer size #{total}" if off + bytes.bytesize > total

        ptr[off, bytes.bytesize] = bytes if bytes.bytesize > 0
        bytes.bytesize
      end
    end

    # Typed `read_*` and `write_*` helpers below copy and pack/unpack elements
    # between the underlying `Fiddle::Pointer` and Ruby `Array`/`Numeric` values.
    # Use `#pointer` for direct zero-copy mmap access.
    def read_uint8_array(offset: 0, count: nil)
      read_packed("C*", 1, offset: offset, count: count)
    end

    def write_uint8_array(values, offset: 0)
      write_packed(values, "C*", 1, offset: offset)
    end

    def read_int32_array(offset: 0, count: nil)
      read_packed("l<*", 4, offset: offset, count: count)
    end

    def write_int32_array(values, offset: 0)
      write_packed(values, "l<*", 4, offset: offset)
    end

    def read_int64(index = 0)
      idx = Integer(index)
      raise RangeError, "negative index #{idx}" if idx < 0

      read_packed("q<", 8, offset: idx * 8, count: 1).first
    end

    def write_int64(index, value)
      idx = Integer(index)
      raise RangeError, "negative index #{idx}" if idx < 0

      write_packed([Integer(value)], "q<", 8, offset: idx * 8)
      value
    end

    def read_int64_array(offset: 0, count: nil)
      read_packed("q<*", 8, offset: offset, count: count)
    end

    def write_int64_array(values, offset: 0)
      write_packed(values, "q<*", 8, offset: offset)
    end

    def read_float32_array(offset: 0, count: nil)
      read_packed("e*", 4, offset: offset, count: count)
    end

    def write_float32_array(values, offset: 0)
      write_packed(values, "e*", 4, offset: offset)
    end

    def read_float64(index = 0)
      idx = Integer(index)
      raise RangeError, "negative index #{idx}" if idx < 0

      read_packed("E", 8, offset: idx * 8, count: 1).first
    end

    def write_float64(index, value)
      idx = Integer(index)
      raise RangeError, "negative index #{idx}" if idx < 0

      write_packed([Float(value)], "E", 8, offset: idx * 8)
      value
    end

    # Copies packed IEEE-754 float64 elements from the `Fiddle::Pointer` into a Ruby `Array`.
    def read_float64_array(offset: 0, count: nil)
      read_packed("E*", 8, offset: offset, count: count)
    end

    # Packs a Ruby `Array` of numeric values and copies the bytes into the `Fiddle::Pointer`.
    def write_float64_array(values, offset: 0)
      write_packed(values, "E*", 8, offset: offset)
    end

    private

    def read_packed(format, elem_size, offset: 0, count: nil)
      off = Integer(offset)
      raise RangeError, "negative offset #{off}" if off < 0

      @arena.with_data_pointer(@slot_id, @generation) do |ptr|
        total = ptr.size
        raise RangeError, "offset #{off} exceeds buffer size #{total}" if off > total

        elems = count.nil? ? ((total - off) / elem_size) : Integer(count)
        raise RangeError, "negative count #{elems}" if elems < 0

        byte_len = elems * elem_size
        raise RangeError, "read [#{off}, #{off + byte_len}) exceeds buffer size #{total}" if off + byte_len > total
        return [] if elems == 0

        ptr[off, byte_len].unpack(format)
      end
    end

    def write_packed(values, format, elem_size, offset: 0)
      arr = values.to_a
      return 0 if arr.empty?

      packed = arr.pack(format)
      raise ArgumentError, "packed payload alignment mismatch" unless (packed.bytesize % elem_size).zero?

      write_bytes(packed, offset)
      arr.length
    end
  end

  # Managed handle to a shared-memory `pd_arena_t*` arena.
  class Arena
    # Separate state box so ObjectSpace finalizer never holds a reference to Arena or Fiddle::Pointer.
    State = Struct.new(:ptr, :closed, :live_leases, :mutex)
    private_constant :State

    attr_reader :name

    def self.with_state_lock(state)
      if state.mutex.owned?
        yield
      else
        state.mutex.synchronize { yield }
      end
    end

    def self.close_unleased_ptr(ptr)
      Native.pd_arena_close(ptr) if ptr && !ptr.null?
    end

    def self.close_state(state)
      ptr_to_close = nil
      with_state_lock(state) do
        state.closed = true
        if state.live_leases.zero? && state.ptr && !state.ptr.null?
          ptr_to_close = state.ptr
          state.ptr = nil
        end
      end
      close_unleased_ptr(ptr_to_close)
    end

    def self.release_lease(state)
      ptr_to_close = nil
      with_state_lock(state) do
        state.live_leases -= 1 if state.live_leases > 0
        if state.closed && state.live_leases.zero? && state.ptr && !state.ptr.null?
          ptr_to_close = state.ptr
          state.ptr = nil
        end
      end
      close_unleased_ptr(ptr_to_close)
    end

    def self.make_finalizer(state)
      proc do
        close_state(state)
      end
    end

    def self.make_lease_finalizer(state)
      proc do
        release_lease(state)
      end
    end

    def self.create(name, arena_bytes, ring_capacity: MIN_RING_CAP, seed: 1)
      Native.ensure_loaded!
      c_name = Native.validate_c_string!(name, :name)
      bytes = Native.validate_u64!(arena_bytes, :arena_bytes)
      ring_cap = Native.validate_u32!(ring_capacity, :ring_capacity)
      seed_val = Native.validate_u64!(seed, :seed)

      ptr = nil
      err = Native.with_i32_out do |out_err|
        ptr = Native.pd_arena_create(c_name, bytes, ring_cap, seed_val, out_err)
      end
      Native.check_status!(err, "pd_arena_create(#{c_name})")
      raise Error, "pd_arena_create returned NULL without error" if ptr.nil? || ptr.null?

      arena = new(c_name, ptr)
      return arena unless block_given?

      begin
        yield arena
      ensure
        arena.close
      end
    end

    def self.open(name)
      Native.ensure_loaded!
      c_name = Native.validate_c_string!(name, :name)

      ptr = nil
      err = Native.with_i32_out do |out_err|
        ptr = Native.pd_arena_open(c_name, out_err)
      end
      Native.check_status!(err, "pd_arena_open(#{c_name})")
      raise Error, "pd_arena_open returned NULL without error" if ptr.nil? || ptr.null?

      arena = new(c_name, ptr)
      return arena unless block_given?

      begin
        yield arena
      ensure
        arena.close
      end
    end

    def self.unlink(name, missing_ok: false)
      PolyDet.unlink(name, missing_ok: missing_ok)
    end

    def initialize(name, ptr)
      @name = name.dup.freeze
      @state = State.new(ptr, false, 0, Mutex.new)
      @cursors = {}
      @cursor_mutex = Mutex.new
      ObjectSpace.define_finalizer(self, self.class.make_finalizer(@state))
    end
    private_class_method :new

    def closed?
      self.class.with_state_lock(@state) { @state.closed }
    end

    def close
      self.class.close_state(@state)
      nil
    end

    def register_actor(actor_id, runtime: Runtime::RUBY)
      check_open!
      aid = Native.validate_u32!(actor_id, :actor_id)
      rt = Runtime.resolve(runtime)
      rc = with_arena_ptr { |ptr| Native.pd_arena_register_actor(ptr, aid, rt) }
      Native.check_status!(rc, "pd_arena_register_actor")
      true
    end

    def stats
      check_open!
      Native::StatsStruct.malloc(Fiddle::RUBY_FREE) do |st|
        rc = with_arena_ptr { |ptr| Native.pd_arena_stats(ptr, st.to_ptr) }
        Native.check_status!(rc, "pd_arena_stats")
        Stats.from_struct(st)
      end
    end

    def verify_heap
      check_open!
      rc = with_arena_ptr { |ptr| Native.pd_arena_verify_heap(ptr) }
      Native.check_status!(rc, "pd_arena_verify_heap")
      true
    end

    def alloc_buffer(size = nil, actor_id: 0, runtime: Runtime::RUBY,
                     dtype: DType::BYTES, shape: nil, strides: nil)
      check_open!
      dtype_id = DType.resolve(dtype)
      runtime_id = Runtime.resolve(runtime)
      aid = Native.validate_u32!(actor_id, :actor_id)

      shape_arr = parse_non_negative_dims(shape, "shape dimensions", max_dims: MAX_DIMS)
      ndim = shape_arr ? shape_arr.length : 0
      strides_arr = parse_non_negative_dims(strides, "strides")
      if strides_arr && strides_arr.length != ndim
        raise ArgumentError, "strides length (#{strides_arr.length}) must match shape ndim (#{ndim})"
      end

      byte_size = resolve_alloc_byte_size(size, shape_arr, dtype_id)

      slot_id = 0
      generation = 0
      rc = Status::OK
      Native.with_optional_i64_array(shape_arr) do |shape_ptr|
        Native.with_optional_i64_array(strides_arr) do |strides_ptr|
          slot_id, generation = Native.with_two_u32_out do |out_slot, out_gen|
            rc = with_arena_ptr do |ptr|
              Native.pd_buf_alloc(
                ptr, aid, runtime_id, byte_size, dtype_id,
                ndim, shape_ptr, strides_ptr, out_slot, out_gen
              )
            end
          end
        end
      end
      Native.check_status!(rc, "pd_buf_alloc")

      desc = buffer_info(slot_id)
      Buffer.new(
        arena: self,
        slot_id: slot_id,
        generation: generation,
        size: desc.size,
        actor_id: aid,
        runtime: runtime_id,
        dtype: desc.dtype,
        shape: desc.shape,
        strides: desc.strides
      )
    end

    def alloc_bytes(size, actor_id: 0, runtime: Runtime::RUBY)
      alloc_buffer(size, actor_id: actor_id, runtime: runtime, dtype: DType::BYTES)
    end

    def alloc_float64(count_or_shape, actor_id: 0, runtime: Runtime::RUBY)
      shape = count_or_shape.is_a?(Array) ? count_or_shape : [Integer(count_or_shape)]
      alloc_buffer(nil, actor_id: actor_id, runtime: runtime, dtype: DType::FLOAT64, shape: shape)
    end

    def alloc_int64(count_or_shape, actor_id: 0, runtime: Runtime::RUBY)
      shape = count_or_shape.is_a?(Array) ? count_or_shape : [Integer(count_or_shape)]
      alloc_buffer(nil, actor_id: actor_id, runtime: runtime, dtype: DType::INT64, shape: shape)
    end

    def buffer_info(slot_id)
      check_open!
      sid = Native.validate_u32!(slot_id, :slot_id)
      Native::BufDescStruct.malloc(Fiddle::RUBY_FREE) do |st|
        rc = with_arena_ptr { |ptr| Native.pd_buf_info(ptr, sid, st.to_ptr) }
        Native.check_status!(rc, "pd_buf_info")
        BufferDesc.from_struct(st)
      end
    end

    # Returns a direct zero-copy `Fiddle::Pointer` backed by an arena lease until GC.
    def data_pointer(slot_id, generation)
      fetch_buffer_pointer(slot_id, generation, transfer_lease: true)
    end

    # Yields a scoped `Fiddle::Pointer` while holding an arena lease, releasing it on return.
    def with_data_pointer(slot_id, generation, &block)
      return data_pointer(slot_id, generation) unless block

      fetch_buffer_pointer(slot_id, generation, transfer_lease: false, &block)
    end

    # Wraps an existing `(slot_id, generation)` buffer after checking liveness.
    def buffer(slot_id, generation, actor_id: 0, runtime: Runtime::RUBY)
      sid = Native.validate_u32!(slot_id, :slot_id)
      gen = Native.validate_u32!(generation, :generation)
      aid = Native.validate_u32!(actor_id, :actor_id)
      rt = Runtime.resolve(runtime)

      desc = Native.validate_live_desc!(buffer_info(sid), sid, gen)
      with_data_pointer(sid, gen) { |_ptr| nil }

      Buffer.new(
        arena: self,
        slot_id: sid,
        generation: gen,
        size: desc.size,
        actor_id: aid,
        runtime: rt,
        dtype: desc.dtype,
        shape: desc.shape,
        strides: desc.strides
      )
    end

    def acquire(slot_id, generation)
      check_open!
      sid = Native.validate_u32!(slot_id, :slot_id)
      gen = Native.validate_u32!(generation, :generation)
      rc = with_arena_ptr { |ptr| Native.pd_buf_acquire(ptr, sid, gen) }
      Native.check_status!(rc, "pd_buf_acquire")
      buffer(sid, gen)
    end

    def release(slot_id, generation, actor_id: 0, runtime: Runtime::RUBY, prev_causal_seq: 0)
      check_open!
      sid = Native.validate_u32!(slot_id, :slot_id)
      gen = Native.validate_u32!(generation, :generation)
      aid = Native.validate_u32!(actor_id, :actor_id)
      rt = Runtime.resolve(runtime)
      prev_seq = Native.extract_causal_seq(prev_causal_seq)

      rc = Status::OK
      out_seq = Native.with_u64_out do |seq_ptr|
        rc = with_arena_ptr { |ptr| Native.pd_buf_release(ptr, aid, rt, sid, gen, prev_seq, seq_ptr) }
      end
      Native.check_status!(rc, "pd_buf_release")
      out_seq
    end

    def publish(slot_or_buffer, generation = nil, actor_id: nil, runtime: nil,
                prev_causal_seq: 0, tag: nil, meta: nil)
      check_open!
      if slot_or_buffer.is_a?(Buffer)
        sid = slot_or_buffer.slot_id
        gen = generation.nil? ? slot_or_buffer.generation : Native.validate_u32!(generation, :generation)
        aid = Native.validate_u32!(actor_id.nil? ? slot_or_buffer.actor_id : actor_id, :actor_id)
        rt = Runtime.resolve(runtime.nil? ? slot_or_buffer.runtime : runtime)
      else
        raise ArgumentError, "generation is required when publishing by slot_id" if generation.nil?

        sid = Native.validate_u32!(slot_or_buffer, :slot_id)
        gen = Native.validate_u32!(generation, :generation)
        aid = Native.validate_u32!(actor_id.nil? ? 0 : actor_id, :actor_id)
        rt = Runtime.resolve(runtime.nil? ? Runtime::RUBY : runtime)
      end

      prev_seq = Native.extract_causal_seq(prev_causal_seq)
      c_tag = Native.validate_c_string!(tag, :tag, allow_nil: true)

      rc = Status::OK
      seq = 0
      ts = 0
      Native.with_optional_meta(meta) do |meta_ptr|
        seq, ts = Native.with_two_u64_out do |out_seq, out_ts|
          rc = with_arena_ptr do |ptr|
            Native.pd_publish(
              ptr, aid, rt, sid, gen, prev_seq, c_tag, meta_ptr, out_seq, out_ts
            )
          end
        end
      end
      Native.check_status!(rc, "pd_publish")
      PublishReceipt.new(seq, ts)
    end

    def consume_next_with_cursor(actor_id, cursor = 0, runtime: Runtime::RUBY)
      check_open!
      aid = Native.validate_u32!(actor_id, :actor_id)
      rt = Runtime.resolve(runtime)
      cur_val = Native.validate_u64!(cursor.respond_to?(:seq) ? cursor.seq : cursor, :cursor_seq)

      rc = Status::OK
      event = nil
      new_cursor = Native.with_u64_out do |cur_ptr|
        cur_ptr[0, 8] = [cur_val].pack("Q<")
        Native::EventStruct.malloc(Fiddle::RUBY_FREE) do |ev_st|
          rc = with_arena_ptr { |ptr| Native.pd_consume_next(ptr, aid, rt, cur_ptr, ev_st.to_ptr) }
          if rc == Status::OK
            updated = cur_ptr[0, 8].unpack1("Q<")
            event = Event.from_struct(ev_st, next_cursor: updated)
          end
        end
      end
      Native.check_status!(rc, "pd_consume_next")
      cursor.seq = new_cursor if cursor.respond_to?(:seq=)
      [event, new_cursor]
    end

    def consume_next(actor_id, cursor = nil, runtime: Runtime::RUBY)
      check_open!
      aid = Native.validate_u32!(actor_id, :actor_id)
      return consume_next_with_cursor(aid, cursor, runtime: runtime).first unless cursor.nil?

      @cursor_mutex.synchronize do
        cur = (@cursors[aid] ||= 0)
        event, new_cursor = consume_next_with_cursor(aid, cur, runtime: runtime)
        @cursors[aid] = new_cursor
        event
      end
    end

    def try_consume_next(actor_id, cursor = nil, runtime: Runtime::RUBY)
      consume_next(actor_id, cursor, runtime: runtime)
    rescue EmptyError
      nil
    end

    def reset_cursor(actor_id, seq = 0)
      check_open!
      aid = Native.validate_u32!(actor_id, :actor_id)
      seq_val = Native.validate_u64!(seq, :seq)
      @cursor_mutex.synchronize do
        @cursors[aid] = seq_val
      end
      seq_val
    end

    def verify_crc(slot_id, generation, expected_crc = nil)
      check_open!
      sid = Native.validate_u32!(slot_id, :slot_id)
      gen = Native.validate_u32!(generation, :generation)
      crc =
        if expected_crc.nil?
          desc = Native.validate_live_desc!(buffer_info(sid), sid, gen)
          if desc.state != SlotState::PUBLISHED
            raise InvalidError.new(
              "cannot verify implicit CRC on unpublished buffer",
              Status::ERR_INVALID
            )
          end
          desc.crc32c
        else
          Native.validate_u32!(expected_crc, :expected_crc)
        end

      rc = with_arena_ptr { |ptr| Native.pd_verify_buf_crc(ptr, sid, gen, crc) }
      Native.check_status!(rc, "pd_verify_buf_crc")
      true
    end

    def log_event(actor_id: 0, runtime: Runtime::RUBY, op: Op::CUSTOM,
                  slot_id: nil, generation: 0, prev_causal_seq: 0, tag: nil, meta: nil)
      check_open!
      aid = Native.validate_u32!(actor_id, :actor_id)
      rt = Runtime.resolve(runtime)
      op_id = Op.resolve(op)
      gen = Native.validate_u32!(generation, :generation)
      sid = slot_id.nil? ? (gen.zero? ? Native::UINT32_MAX : 0) : Native.validate_u32!(slot_id, :slot_id)
      prev_seq = Native.extract_causal_seq(prev_causal_seq)
      c_tag = Native.validate_c_string!(tag, :tag, allow_nil: true)

      rc = Status::OK
      seq = 0
      ts = 0
      Native.with_optional_meta(meta) do |meta_ptr|
        seq, ts = Native.with_two_u64_out do |out_seq, out_ts|
          rc = with_arena_ptr do |ptr|
            Native.pd_log_event(
              ptr, aid, rt, op_id, sid, gen, prev_seq, c_tag, meta_ptr, out_seq, out_ts
            )
          end
        end
      end
      Native.check_status!(rc, "pd_log_event")
      PublishReceipt.new(seq, ts)
    end

    def event_count
      check_open!
      with_arena_ptr { |ptr| Native.pd_event_count(ptr) }
    end

    def read_event(seq)
      check_open!
      seq_val = Native.validate_u64!(seq, :seq)
      Native::EventStruct.malloc(Fiddle::RUBY_FREE) do |ev_st|
        rc = with_arena_ptr { |ptr| Native.pd_read_event(ptr, seq_val, ev_st.to_ptr) }
        Native.check_status!(rc, "pd_read_event")
        Event.from_struct(ev_st)
      end
    end

    def export_trace(path)
      check_open!
      c_path = Native.validate_c_string!(path, :path)
      rc = with_arena_ptr { |ptr| Native.pd_trace_export(ptr, c_path) }
      Native.check_status!(rc, "pd_trace_export(#{c_path})")
      c_path
    end

    def verify_arena(raise_on_error: true)
      check_open!
      Native::VerifyReportStruct.malloc(Fiddle::RUBY_FREE) do |rep_st|
        rc = with_arena_ptr { |ptr| Native.pd_trace_verify_arena(ptr, rep_st.to_ptr) }
        report = VerifyReport.from_struct(rep_st)
        Native.check_status!(rc, "pd_trace_verify_arena", report: report) if raise_on_error && rc != Status::OK
        report
      end
    end

    private

    def check_open!
      is_closed = self.class.with_state_lock(@state) { @state.closed || @state.ptr.nil? || @state.ptr.null? }
      raise Error, "Arena '#{@name}' is closed" if is_closed
    end

    def acquire_arena_lease
      arena_p = nil
      self.class.with_state_lock(@state) do
        unless @state.closed || @state.ptr.nil? || @state.ptr.null?
          arena_p = @state.ptr
          @state.live_leases += 1
        end
      end
      raise Error, "Arena '#{@name}' is closed" if arena_p.nil?

      arena_p
    end

    def with_arena_ptr
      arena_p = acquire_arena_lease
      begin
        yield arena_p
      ensure
        self.class.release_lease(@state)
      end
    end

    def fetch_buffer_pointer(slot_id, generation, transfer_lease: false)
      sid = Native.validate_u32!(slot_id, :slot_id)
      gen = Native.validate_u32!(generation, :generation)
      arena_p = acquire_arena_lease
      lease_kept = false
      begin
        ptr = nil
        byte_size = Native.with_u64_out do |out_size|
          ptr = Native.pd_buf_data_ptr(arena_p, sid, gen, out_size)
        end
        raise_data_ptr_error!(sid, gen) if ptr.nil? || ptr.null?

        fiddle_ptr = Fiddle::Pointer.new(ptr.to_i, byte_size)
        if transfer_lease
          ObjectSpace.define_finalizer(fiddle_ptr, self.class.make_lease_finalizer(@state))
          lease_kept = true
          fiddle_ptr
        else
          yield fiddle_ptr
        end
      ensure
        self.class.release_lease(@state) unless lease_kept
      end
    end

    def parse_non_negative_dims(values, label, max_dims: nil)
      return nil if values.nil?

      arr = Array(values).map { |v| Integer(v) }
      if max_dims && arr.length > max_dims
        raise ArgumentError, "#{label} (#{arr.length}) exceed MAX_DIMS (#{max_dims})"
      end

      arr.each do |val|
        raise ArgumentError, "#{label} must be non-negative" if val.negative?
        raise ArgumentError, "#{label} value #{val} exceeds int64 max" if val > Native::INT64_MAX
      end
      arr
    end

    def resolve_alloc_byte_size(size, shape_arr, dtype_id)
      return Native.validate_u64!(size, :size) unless size.nil?
      raise ArgumentError, "either size or shape must be provided" unless shape_arr

      elem_count = shape_arr.reduce(1, :*)
      if elem_count.zero?
        raise InvalidError.new("zero-byte buffers are not supported", Status::ERR_INVALID)
      end

      elem_width = DType.byte_size(dtype_id)
      if elem_count > Native::UINT64_MAX / elem_width
        raise ArgumentError, "buffer byte size overflows uint64"
      end

      elem_count * elem_width
    end

    def raise_data_ptr_error!(sid, gen)
      Native.validate_live_desc!(buffer_info(sid), sid, gen)
      raise Error.new("buffer data pointer unavailable (slot=#{sid}, gen=#{gen})", Status::ERR_INVALID)
    end
  end

  # Immutable 24-byte lock-free SPSC notification message (`pd_fast_msg_t`).
  class FastMsg
    attr_reader :slot_id, :generation, :seq, :meta

    def self.from_struct(st)
      new(
        slot_id: st.slot_id,
        generation: st.generation,
        seq: st.seq,
        meta: st.meta
      )
    end

    def initialize(slot_id:, generation:, seq: 0, meta: 0)
      @slot_id = Native.validate_u32!(slot_id, :slot_id)
      @generation = Native.validate_u32!(generation, :generation)
      @seq = Native.validate_u64!(seq, :seq)
      @meta = Native.validate_u64!(meta, :meta)
      freeze
    end

    def to_h
      {
        slot_id: @slot_id,
        generation: @generation,
        seq: @seq,
        meta: @meta
      }
    end

    def ==(other)
      other.is_a?(FastMsg) && to_h == other.to_h
    end
  end

  # Incremental 4 KiB page-granular CRC32C tracker (`pd_page_crc_*`).
  class PageCRC
    attr_reader :nbytes, :page_count, :root_crc

    def initialize(target)
      Native.ensure_loaded!
      ptr = target.is_a?(Buffer) ? target.pointer : target
      unless ptr.is_a?(Fiddle::Pointer)
        raise TypeError, "PageCRC requires a Fiddle::Pointer or PolyDet::Buffer, got #{target.class}"
      end
      raise ArgumentError, "pointer must not be null" if ptr.null?

      @owner = target
      @ptr = ptr
      @nbytes = ptr.size
      @page_count = Native.pd_page_crc_count(@nbytes)
      @pages_ptr = @page_count > 0 ? Fiddle::Pointer.malloc(@page_count * 4, Fiddle::RUBY_FREE) : nil
      @root_ptr = Fiddle::Pointer.malloc(4, Fiddle::RUBY_FREE)
      @bad_page_ptr = Fiddle::Pointer.malloc(8, Fiddle::RUBY_FREE)
      @root_crc = 0
    end

    def compute
      rc = Native.pd_page_crc_compute(@ptr, @nbytes, @pages_ptr, @page_count, @root_ptr)
      Native.check_status!(rc, "pd_page_crc_compute")
      @root_crc = @root_ptr[0, 4].unpack1("L<")
    end

    def update_range(dirty_off, dirty_len)
      off = Native.validate_u64!(dirty_off, :dirty_off)
      len = Native.validate_u64!(dirty_len, :dirty_len)
      rc = Native.pd_page_crc_update_range(@ptr, @nbytes, off, len, @pages_ptr, @page_count, @root_ptr)
      Native.check_status!(rc, "pd_page_crc_update_range")
      @root_crc = @root_ptr[0, 4].unpack1("L<")
    end

    def verify(raise_on_error: true)
      @bad_page_ptr[0, 8] = [0].pack("Q<")
      rc = Native.pd_page_crc_verify(@ptr, @nbytes, @pages_ptr, @page_count, @bad_page_ptr)
      return true if rc == Status::OK

      if rc == Status::ERR_CORRUPT
        if raise_on_error
          bad_page = @bad_page_ptr[0, 8].unpack1("Q<")
          raise CorruptDataError.new("page CRC mismatch at page #{bad_page}", rc)
        end
        return false
      end

      Native.check_status!(rc, "pd_page_crc_verify")
      false
    end

    def first_bad_page
      @bad_page_ptr[0, 8].unpack1("Q<")
    end

    def page_crcs
      return [] if @page_count.zero? || @pages_ptr.nil?

      @pages_ptr[0, @page_count * 4].unpack("L<#{@page_count}")
    end
  end

  # Wait-free cache-line-aligned SPSC ring (`pd_fast_ring_t`).
  class FastRing
    def self.bytes_for(capacity)
      Native.ensure_loaded!
      cap = Native.validate_u32!(capacity, :capacity)
      bytes = Native.pd_fast_ring_bytes(cap)
      if bytes.zero?
        raise InvalidError.new(
          "invalid FastRing capacity #{cap} (must be power of two >= #{FAST_RING_MIN_CAP})",
          Status::ERR_INVALID
        )
      end
      bytes
    end

    def self.init(backing, capacity)
      ring = new(backing, capacity: capacity, attach: false)
      return ring unless block_given?

      begin
        yield ring
      ensure
        ring.close
      end
    end

    def self.attach(backing)
      ring = new(backing, attach: true)
      return ring unless block_given?

      begin
        yield ring
      ensure
        ring.close
      end
    end

    def initialize(backing, capacity: nil, attach: false)
      Native.ensure_loaded!
      ptr = backing.is_a?(Buffer) ? backing.pointer : backing
      unless ptr.is_a?(Fiddle::Pointer)
        raise TypeError, "FastRing requires a Fiddle::Pointer or PolyDet::Buffer, got #{backing.class}"
      end
      raise ArgumentError, "pointer must not be null" if ptr.null?

      @backing = backing
      ring_ptr = if attach
        Native.pd_fast_ring_attach(ptr, ptr.size)
      else
        cap = Native.validate_u32!(capacity, :capacity)
        Native.pd_fast_ring_init(ptr, ptr.size, cap)
      end

      if ring_ptr.nil? || ring_ptr.null?
        op = attach ? "pd_fast_ring_attach" : "pd_fast_ring_init"
        raise InvalidError.new("#{op} failed (check 64-byte alignment, size, or capacity)", Status::ERR_INVALID)
      end

      @ring_ptr = ring_ptr
      @tx_st = Native::FastMsgStruct.malloc(Fiddle::RUBY_FREE)
      @rx_st = Native::FastMsgStruct.malloc(Fiddle::RUBY_FREE)
    end

    def pointer
      raise InvalidError.new("FastRing is closed", Status::ERR_INVALID) if closed?

      @ring_ptr
    end

    def closed?
      @ring_ptr.nil? || @ring_ptr.null?
    end

    def close
      @ring_ptr = nil
      @backing = nil
      nil
    end

    def push(slot_or_msg, generation = 0, seq: 0, meta: 0)
      return nil if try_push(slot_or_msg, generation, seq: seq, meta: meta)

      Native.check_status!(Status::ERR_OVERFLOW, "pd_fast_ring_push")
    end

    def try_push(slot_or_msg, generation = 0, seq: 0, meta: 0)
      rptr = pointer
      if slot_or_msg.is_a?(FastMsg)
        @tx_st.slot_id = slot_or_msg.slot_id
        @tx_st.generation = slot_or_msg.generation
        @tx_st.seq = slot_or_msg.seq
        @tx_st.meta = slot_or_msg.meta
      else
        @tx_st.slot_id = Native.validate_u32!(slot_or_msg, :slot_id)
        @tx_st.generation = Native.validate_u32!(generation, :generation)
        @tx_st.seq = Native.validate_u64!(seq, :seq)
        @tx_st.meta = Native.validate_u64!(meta, :meta)
      end

      rc = Native.pd_fast_ring_push(rptr, @tx_st.to_ptr)
      return true if rc == Status::OK
      return false if rc == Status::ERR_OVERFLOW || rc == Status::ERR_BUSY

      Native.check_status!(rc, "pd_fast_ring_push")
      false
    end

    def pop
      msg = try_pop
      return msg unless msg.nil?

      Native.check_status!(Status::ERR_EMPTY, "pd_fast_ring_pop")
    end

    def try_pop
      rptr = pointer
      rc = Native.pd_fast_ring_pop(rptr, @rx_st.to_ptr)
      return FastMsg.from_struct(@rx_st) if rc == Status::OK
      return nil if rc == Status::ERR_EMPTY

      Native.check_status!(rc, "pd_fast_ring_pop")
      nil
    end
  end

  # Coalesced Linux eventfd wake/wait primitive paired with `FastRing`.
  class Notifier
    def self.make_finalizer(state)
      proc do
        ptr = state[0]
        if ptr && !ptr.null?
          state[0] = nil
          Native.pd_notifier_close(ptr) if Native.loaded?
        end
      end
    end

    def self.create
      Native.ensure_loaded!
      ptr = Native.pd_notifier_create
      raise IoError.new("pd_notifier_create failed", Status::ERR_IO) if ptr.nil? || ptr.null?

      n = new(ptr)
      return n unless block_given?

      begin
        yield n
      ensure
        n.close
      end
    end

    def self.from_fd(fd)
      Native.ensure_loaded!
      raw_fd = Native.validate_i32!(fd, :fd)
      raise InvalidError.new("fd must be non-negative", Status::ERR_INVALID) if raw_fd < 0

      ptr = Native.pd_notifier_from_fd(raw_fd)
      raise IoError.new("pd_notifier_from_fd(#{raw_fd}) failed", Status::ERR_IO) if ptr.nil? || ptr.null?

      n = new(ptr)
      return n unless block_given?

      begin
        yield n
      ensure
        n.close
      end
    end

    def initialize(ptr)
      @mutex = Mutex.new
      @state = [ptr]
      ObjectSpace.define_finalizer(self, self.class.make_finalizer(@state))
    end

    def closed?
      @mutex.synchronize do
        @state[0].nil? || @state[0].null?
      end
    end

    def fd
      raw_fd = Native.pd_notifier_fd(active_ptr!)
      raise InvalidError.new("Notifier fd is invalid", Status::ERR_INVALID) if raw_fd < 0

      raw_fd
    end

    def wake(ring)
      Native.check_status!(Native.pd_notifier_wake(active_ptr!, ring.pointer), "pd_notifier_wake")
      nil
    end

    def wait(ring, timeout_ms: -1)
      tms = Native.validate_i32!(timeout_ms, :timeout_ms)
      rc = Native.pd_notifier_wait(active_ptr!, ring.pointer, tms)
      return true if rc == Status::OK
      return false if rc == Status::ERR_EMPTY

      Native.check_status!(rc, "pd_notifier_wait")
      false
    end

    def close
      ptr = @mutex.synchronize do
        p = @state[0]
        @state[0] = nil
        p
      end
      Native.pd_notifier_close(ptr) if ptr && !ptr.null?
      nil
    end

    private

    def active_ptr!
      @mutex.synchronize do
        ptr = @state[0]
        raise InvalidError.new("Notifier is closed", Status::ERR_INVALID) if ptr.nil? || ptr.null?

        ptr
      end
    end
  end

  # Trace verification and deterministic replay driver.
  class Replayer
    attr_reader :path

    def self.open(path)
      new(path)
    end

    def self.verify_file(path, raise_on_error: true)
      PolyDet.verify_trace_file(path, raise_on_error: raise_on_error)
    end

    def self.replay_file(path, raise_on_error: true)
      PolyDet.replay_trace_file(path, raise_on_error: raise_on_error)
    end

    def initialize(path)
      @path = Native.validate_c_string!(path, :path).dup.freeze
    end

    def verify(raise_on_error: true)
      self.class.verify_file(@path, raise_on_error: raise_on_error)
    end

    def replay(raise_on_error: true)
      self.class.replay_file(@path, raise_on_error: raise_on_error)
    end
  end

  class << self
    def library_path
      Native.loaded? ? Native.loaded_path : Native.candidate_library_path
    end

    def load_library!(path = nil)
      Native.load!(path)
    end

    def loaded?
      Native.loaded?
    end

    def unlink(name, missing_ok: false)
      Native.ensure_loaded!
      c_name = Native.validate_c_string!(name, :name)
      rc = Native.pd_arena_unlink(c_name)
      return false if missing_ok && rc == Status::ERR_NOENT

      Native.check_status!(rc, "pd_arena_unlink(#{c_name})")
      true
    end

    def verify_trace_file(path, raise_on_error: true)
      Native.ensure_loaded!
      c_path = Native.validate_c_string!(path, :path)
      Native::VerifyReportStruct.malloc(Fiddle::RUBY_FREE) do |rep_st|
        rc = Native.pd_trace_verify_file(c_path, rep_st.to_ptr)
        report = VerifyReport.from_struct(rep_st)
        Native.check_status!(rc, "pd_trace_verify_file(#{c_path})", report: report) if raise_on_error && rc != Status::OK
        report
      end
    end

    def replay_trace_file(path, raise_on_error: true)
      Native.ensure_loaded!
      c_path = Native.validate_c_string!(path, :path)
      Native::VerifyReportStruct.malloc(Fiddle::RUBY_FREE) do |rep_st|
        rc = Status::OK
        replayed, final_hash = Native.with_two_u64_out do |out_events, out_hash|
          rc = Native.pd_trace_replay_file(c_path, out_events, out_hash, rep_st.to_ptr)
        end
        report = VerifyReport.from_struct(rep_st)
        Native.check_status!(rc, "pd_trace_replay_file(#{c_path})", report: report) if raise_on_error && rc != Status::OK
        ReplayResult.new(
          replayed_events: replayed,
          final_state_hash: final_hash,
          report: report
        )
      end
    end

    def crc32c(data, length = nil)
      Native.ensure_loaded!
      if data.is_a?(Fiddle::Pointer)
        len = length.nil? ? data.size : Native.validate_u64!(length, :length)
        return Native.pd_crc32c(len.zero? ? nil : data, len)
      end

      bytes = String(data).b
      len = length.nil? ? bytes.bytesize : Native.validate_u64!(length, :length)
      raise RangeError, "length #{len} exceeds data bytesize #{bytes.bytesize}" if len > bytes.bytesize

      Native.pd_crc32c(len.zero? ? nil : bytes, len)
    end

    def crc32c_fast(data, length = nil)
      Native.ensure_loaded!
      if data.is_a?(Fiddle::Pointer)
        len = length.nil? ? data.size : Native.validate_u64!(length, :length)
        return Native.pd_crc32c_fast(len.zero? ? nil : data, len)
      end

      bytes = String(data).b
      len = length.nil? ? bytes.bytesize : Native.validate_u64!(length, :length)
      raise RangeError, "length #{len} exceeds data bytesize #{bytes.bytesize}" if len > bytes.bytesize

      Native.pd_crc32c_fast(len.zero? ? nil : bytes, len)
    end

    def page_crc_count(length)
      Native.ensure_loaded!
      Native.pd_page_crc_count(Native.validate_u64!(length, :length))
    end

    def prng_next(state)
      Native.ensure_loaded!
      s = Native.validate_u64!(state, :state)
      val = 0
      next_state = Native.with_u64_out do |state_ptr|
        state_ptr[0, 8] = [s].pack("Q<")
        val = Native.pd_prng_next(state_ptr)
      end
      [val, next_state]
    end

    def strerror(status)
      Native.strerror(status)
    end
  end

  # Eagerly bind when the shared library is already built; otherwise defer until first call.
  begin
    candidate = Native.candidate_library_path
    env_lib = ENV["POLYDET_LIB"]
    if (env_lib && !env_lib.empty? && File.exist?(env_lib)) || File.exist?(candidate)
      Native.load!(candidate)
    end
  rescue Error
    # Deferred loading will report exact diagnostics on first native invocation.
  end
end

require_relative "polydet/typed_view" unless defined?(PolyDet::TYPED_VIEW_LOADED)

# PolyDet

[![CI](https://github.com/Shadow-Blades/polydet/actions/workflows/ci.yml/badge.svg)](https://github.com/Shadow-Blades/polydet/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**PolyDet** (*Polyglot Deterministic Engine*) is a zero-dependency **C11 shared-memory engine** (`libpolydet.so`) with idiomatic **Python (`cffi` + NumPy)** and **Ruby (`Fiddle` + RBS)** bindings for **zero-copy cross-process data sharing** and **deterministic causal replay**.

It gives polyglot pipelines (for example, a Ruby worker/API exchanging tensors or buffers with a Python/NumPy ML worker) raw `mmap` shared-memory speed without giving up memory safety, crash resilience, or deterministic debugging.

---

## Why PolyDet?

Passing large payloads across language runtimes over HTTP, JSON, Redis, or pipes copies and serializes data multiple times. Raw `mmap` / POSIX shared memory removes copies, **but introduces four classic failure modes** that PolyDet eliminates at the ABI level:

| Failure Mode in Raw Shared Memory | How PolyDet Prevents It |
| :--- | :--- |
| **Stale Pointer / ABA Use-After-Free** | Every slot carries a monotonic `generation` counter and atomic-safe `refcount`. Accessing or reusing a released slot raises `StaleGenerationError` (`PD_ERR_STALE_GEN`). |
| **Silent Bit-Flips / Torn Writes** | `pd_publish` computes a Castagnoli `CRC32C` (runtime-dispatched `x86_64` SSE4.2 hardware instruction with portable slicing-by-8 C11 fallback) over the live payload; consumers verify integrity via `pd_verify_buf_crc` (`CorruptDataError` / `PD_ERR_CORRUPT`). |
| **Cross-Process Lock Deadlocks** | Uses `PTHREAD_PROCESS_SHARED` + `PTHREAD_MUTEX_ROBUST`. On `EOWNERDEAD`, PolyDet checks `pd_verify_heap_locked` before calling `pthread_mutex_consistent`; corrupted heaps stay `ENOTRECOVERABLE` and return `PD_ERR_CORRUPT` instead of masking corruption. Note: buffer `refcount`s held by a dead peer are not automatically reclaimed. |
| **Unreproducible Multi-Process Races** | Every operation records a global `seq`, Lamport logical timestamp (`lamport_ts`), causal parent (`prev_causal_seq`), and SplitMix64 `state_hash`. Retained event metadata (`oldest_retained_seq == 1`, up to `ring_capacity` events, without payloads) can be exported to `.pdtr` binary traces for offline verification of causal, lifecycle, and state-hash invariants. |

---

## Architecture & Shared-Memory Layout

A single canonical C11 ABI ([`include/polydet.h`](include/polydet.h)) governs all three runtimes (`112`-byte `pd_buf_desc_t`, `128`-byte `pd_event_t`, `80`-byte `pd_arena_stats_t`, `168`-byte `pd_verify_report_t`).

```text
+------------------------------------------------------------------------------+
| Shared Arena (POSIX shm_open or file-backed mmap)                            |
+------------------------------------------------------------------------------+
| 1. pd_arena_header_t                                                         |
|    - Magic (0x50444554 "PDET"), ABI v1, robust process-shared pthread_mutex  |
|    - Global total_events, lamport_ts, seed, SplitMix64 state_hash, actors[64]|
+------------------------------------------------------------------------------+
| 2. Buffer Descriptor Slot Table (4096 x 112 B pd_buf_desc_t)                 |
|    - slot_id, generation, state (FREE/ALLOCATED/PUBLISHED), refcount         |
|    - dtype, ndim, shape[4], strides[4], crc32c, data offset & byte size      |
+------------------------------------------------------------------------------+
| 3. Causal Event Ring Buffer (power-of-2 ring_capacity x 128 B pd_event_t)    |
|    - seq, lamport_ts, prev_causal_seq, actor_id, runtime, op, slot/gen       |
|    - payload_crc32c, payload_bytes, tag[32], meta[2], running state_hash     |
+------------------------------------------------------------------------------+
| 4. 64-Byte Aligned Coalescing Heap (pd_heap_block_t boundary tags)           |
|    - First-fit allocation with block splitting & immediate coalescing        |
|    - Live payload storage mapped zero-copy into Python NumPy & Ruby Fiddle   |
+------------------------------------------------------------------------------+
```

```mermaid
flowchart LR
    Py["Python Process (cffi + NumPy)"] -->|"as_numpy() zero-copy write + pd_publish()"| Arena["Shared Arena (/dev/shm)"]
    Arena -->|"pd_consume_next() + CRC32C verify"| Rb["Ruby Process (Fiddle::Pointer)"]
    Rb -->|"buf.pointer / alloc_float64 + prev_causal_seq"| Arena
    Arena -->|"pd_trace_export()"| Trace[".pdtr Event Metadata Trace"]
    Trace -->|"pd_trace_replay_file()"| Verify["Causal, Lifecycle & State-Hash Verifier"]
```

---

## Quick Start

### 1. Build & Run All Tests (Linux x86_64)

Requirements: `gcc`, `make`, `python3` (>= 3.10) with `cffi` & `numpy`, and `ruby` (>= 3.0) with `fiddle`, `minitest`, and `rbs`.

```bash
git clone https://github.com/Shadow-Blades/polydet.git
cd polydet

# Build libpolydet.so and run C11 tests (standard -O2 and ASan + UBSan)
make all test test-asan

# Run Python CFFI + NumPy unit tests
PYTHONPATH=python python3 -m unittest discover -s python/tests -v

# Validate RBS type signatures (uses `rbs3.0` on Ubuntu 22.04 if `rbs` is not symlinked) and run Ruby Fiddle Minitest suite
RBS_BIN=$(command -v rbs3.0 || command -v rbs)
"$RBS_BIN" -I ruby/sig parse ruby/sig/polydet.rbs
"$RBS_BIN" -I ruby/sig validate --silent
ruby -w -Iruby/lib ruby/test/test_polydet.rb -v

# Run cross-process Python <-> Ruby integration suite & benchmark
PYTHONPATH=python python3 -m unittest discover -s integration -p 'test_*.py' -v
PYTHONPATH=python python3 integration/benchmark.py
```

### 2. Python Producer (Zero-Copy NumPy View)

```python
import numpy as np
from polydet import Arena, Op, Runtime, replay_trace_file

with Arena.create("/dev/shm/demo.arena", 16 * 1024 * 1024, ring_capacity=1024, seed=42) as arena:
    arena.register_actor(1, Runtime.PYTHON)

    buf = arena.alloc_array(1, (64, 64), dtype=np.float64)
    arr = buf.as_numpy()  # writable zero-copy view backed directly by mmap
    arr[:] = np.arange(4096, dtype=np.float64).reshape(64, 64)

    pub_seq, lamport_ts = arena.publish(buf, actor_id=1, tag="py_tensor")
    print(f"Published slot={buf.slot_id} gen={buf.generation} seq={pub_seq} ts={lamport_ts}")
```

### 3. Ruby Consumer (Separate OS Process via Fiddle)

```ruby
require "polydet"

PolyDet::Arena.open("/dev/shm/demo.arena") do |arena|
  arena.register_actor(2, runtime: PolyDet::Runtime::RUBY)

  ev = nil
  loop do
    ev = arena.try_consume_next(2)
    break if ev && ev.op == PolyDet::Op::BUF_PUBLISH

    sleep 0.001 unless ev
  end

  buf = arena.acquire(ev.slot_id, ev.generation)
  arena.verify_crc(ev.slot_id, ev.generation, ev.payload_crc32c)
  consume_rec = arena.log_event(
    actor_id: 2,
    runtime: PolyDet::Runtime::RUBY,
    op: PolyDet::Op::BUF_CONSUME,
    slot_id: ev.slot_id,
    generation: ev.generation,
    prev_causal_seq: ev.seq,
    tag: "rb_ack"
  )

  ptr = buf.pointer # zero-copy Fiddle::Pointer mapped directly over mmap
  first = ptr[0, 8].unpack1("d")
  # Optional: read_float64_array unpacks into a Ruby Array of boxed Float objects
  values = buf.read_float64_array
  puts "Received #{values.length} float64 values, first=#{first}"

  buf.release(actor_id: 2, prev_causal_seq: consume_rec.seq)
end
```

> **Ruby Zero-Copy vs. Array Boxing:** `buf.pointer` returns a zero-copy `Fiddle::Pointer` backed directly by the shared `mmap` region (for raw byte slicing or passing addresses without allocation), whereas `read_float64_array` unpacks the buffer into a Ruby `Array` of `Float` objects.

### 4. Offline Deterministic Trace Verification & Replay

`arena.export_trace("run.pdtr")` exports retained event metadata from the ring buffer (`oldest_retained_seq == 1`, up to `ring_capacity` events, without buffer payloads). `pd_trace_verify_file` and `pd_trace_replay_file` check causal ordering, buffer lifecycle transitions, and the SplitMix64 `state_hash` chain across those records rather than replaying payload bytes. Caller-facing `pd_log_event` / `arena.log_event` restricts operations to `BUF_CONSUME`, `CUSTOM`, and `CHECKPOINT` (forged `ARENA_INIT`, `BUF_ALLOC`, `BUF_PUBLISH`, or `BUF_RELEASE` events are rejected with `PD_ERR_INVALID`):

```python
from polydet import verify_trace_file, replay_trace_file

report = verify_trace_file("run.pdtr", raise_on_error=True)
replay = replay_trace_file("run.pdtr", raise_on_error=True)
assert replay.final_state_hash == report.final_state_hash
```

```ruby
report = PolyDet.verify_trace_file("run.pdtr")
replay = PolyDet.replay_trace_file("run.pdtr")
raise "mismatch" unless replay.ok? && replay.final_state_hash == report.final_state_hash
```

---

## C11 ABI & Reference Tables

### Backing Name Resolution (`pd_arena_create`, `pd_arena_open`, `pd_arena_unlink`)
* `"shm:/name"` or single-slash `"/name"`: opens POSIX shared memory via `shm_open` / `shm_unlink`.
* File paths (e.g., `"/dev/shm/polydet_demo.arena"` or `"./arena.bin"`): opens regular `mmap(..., MAP_SHARED)` backing files via `open` / `ftruncate` / `unlink`.

### Status Codes (`pd_status_t`)

| Code | Name | Meaning |
| :--- | :--- | :--- |
| `0` | `PD_OK` | Operation succeeded |
| `-1` | `PD_ERR_INVALID` | Invalid argument, alignment, ring capacity (power of 2 >= 64), or disallowed `pd_log_event` op |
| `-2` | `PD_ERR_NOMEM` | Insufficient heap capacity, actor slots, or descriptor slots |
| `-3` | `PD_ERR_NOENT` | Arena, slot, or sequence number not found |
| `-4` | `PD_ERR_EXISTS` | Arena or conflicting actor registration already exists |
| `-5` | `PD_ERR_BUSY` | Resource busy |
| `-6` | `PD_ERR_EMPTY` | No unread events beyond `cursor_seq` |
| `-7` | `PD_ERR_CORRUPT` | CRC32C payload mismatch, tampered `.pdtr` trace, corrupted header, or corrupted heap on `EOWNERDEAD` |
| `-8` | `PD_ERR_CAUSAL` | Invalid `prev_causal_seq`, non-monotonic Lamport clock, or invalid lifecycle transition |
| `-9` | `PD_ERR_STALE_GEN` | Buffer slot was freed/reallocated (`expected_gen != actual_gen`) |
| `-10` | `PD_ERR_IO` | Filesystem or lock I/O error |
| `-11` | `PD_ERR_OVERFLOW` | Consumer cursor fell behind overwritten ring buffer entries or refcount overflow |

### Supported Tensor DTypes (`pd_dtype_t`) & Runtimes (`pd_runtime_t`)

* **DTypes:** `BYTES (0)`, `UINT8 (1)`, `INT32 (2)`, `INT64 (3)`, `FLOAT32 (4)`, `FLOAT64 (5)`.
* **Runtimes:** `C (1)`, `PYTHON (2)`, `RUBY (3)`, `GO (4)`, `R (5)` (constants defined in ABI; C, Python, and Ruby runtimes are implemented and tested).

---

## Verified Test & Benchmark Results

All suites passed on Linux `x86_64` (runtime-dispatched SSE4.2 hardware CRC32C with portable slicing-by-8 C11 fallback):

* **C11 Core (`make test` & `make test-asan`):** `10/10` test groups passed (`crc32c & prng`, `arena lifecycle & name resolution`, `heap coalescing & C-contiguous strides`, `refcounting & stale generation ABA`, `multi-process fork() IPC & robust mutex`, `CRC32C bit-flip corruption detection`, `ring wraparound & overflow`, `deterministic replay & trace tampering detection`, `edge cases & multi-thread contention`, and `hardened validation, release atomicity & EOWNERDEAD check`), zero ASan/UBSan/leak errors.
* **Python (`python/tests/test_polydet.py`):** `18/18` `unittest` cases passed.
* **Ruby (`ruby/test/test_polydet.rb` + `ruby/sig/polydet.rbs`):** `14 runs, 192 assertions, 0 failures, 0 errors, 0 skips` under `ruby -w`, plus clean `rbs3.0` parse and validate.
* **Cross-Runtime Integration (`integration/test_cross_runtime.py`):** `4/4` tests passed (Python → Ruby → Python zero-copy `(64, 64)` `float64` tensor pipeline, 100-round concurrent Python ↔ Ruby ping-pong, cross-runtime CRC/ABA/causal/`ev.reserved`/forged `BUF_RELEASE` fault detection, and `< 128 MiB` cross-process memory footprint check — observed `83.14 MiB` combined = `16.00 MiB` shm + `67.14 MiB` RSS).

### Benchmark (`integration/benchmark.py`)

Measured on `x86_64` with `/dev/shm` temporary arenas (`24.00 MiB` shm + `38.84 MiB` RSS = `62.84 MiB` peak Python+Ruby footprint):

| Workload | Iterations | Mean (us) | P50 (us) | P95 (us) | P99 (us) | Ops/s | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4 KiB` intra-arena cycle | 400 | 537.26 | 519.38 | 605.06 | 860.03 | 1861.3 | 7.27 MiB/s |
| `64 KiB` intra-arena cycle | 200 | 576.38 | 539.04 | 683.60 | 1404.50 | 1735.0 | 108.44 MiB/s |
| `1 MiB` intra-arena cycle | 60 | 803.89 | 787.10 | 864.98 | 954.10 | 1244.0 | 1243.96 MiB/s |
| `16 MiB` intra-arena cycle | 12 | 6862.92 | 6382.74 | 9276.63 | 10239.57 | 145.7 | 2331.37 MiB/s |
| `Py->Rb 1MiB ptr` (`Fiddle::Pointer`) | 20 | 1441.66 | 1126.57 | 2206.29 | 2291.08 | 693.6 | 693.65 MiB/s |
| `Py->Rb 1MiB f64[]` (`read_float64_array`) | 20 | 2603.60 | 2539.97 | 3660.61 | 4408.36 | 384.1 | 384.08 MiB/s |

---

## Project Layout

```text
polydet/
├── .github/workflows/ci.yml      # GitHub Actions CI (C11, ASan/UBSan, Python, Ruby, integration)
├── include/polydet.h             # Canonical C11 ABI header
├── src/
│   ├── polydet_internal.h        # Internal structs, robust mutex, SplitMix64 state hash
│   ├── arena.c                   # Arena lifecycle & 64B coalescing allocator
│   ├── ring.c                    # Causal event ring & live CRC verification
│   ├── replay.c                  # Runtime-dispatched CRC32C (SSE4.2 / slicing-by-8), .pdtr export, verify & replay
│   └── tests/test_c_core.c       # C11 + ASan/UBSan test suite
├── python/
│   ├── pyproject.toml
│   ├── polydet/                  # CFFI + NumPy zero-copy package
│   └── tests/test_polydet.py
├── ruby/
│   ├── lib/                      # Ruby 3.0+ Fiddle bindings
│   ├── sig/polydet.rbs           # RBS type signatures
│   └── test/test_polydet.rb
├── integration/
│   ├── test_cross_runtime.py     # Python <-> Ruby zero-copy & fault-injection suite
│   └── benchmark.py              # Throughput & cross-process handoff benchmark
├── Makefile
└── LICENSE                       # MIT License
```

---

## License

Released under the [MIT License](LICENSE).

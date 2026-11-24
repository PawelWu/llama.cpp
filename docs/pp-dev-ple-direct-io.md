# PLE Direct-I/O Backend Implementation Tasks

## Goal
Transplant agentionai's `load_arch_tensors` PLE loader (on-disk, direct I/O + LRU row cache) as `--ple-backend direct-io` to replace the current `CPU_Mapped` tensor path.

## Status: IMPLEMENTED (v1)
- Core loader: `ggml/src/ggml-ple.cpp` + public `ggml/include/ggml-ple.h` (unit-tested standalone).
- Params/CLI: `--ple-backend`, `--ple-cache-mb`, `--ple-io-threads` (+ env vars).
- Wiring: `llama_model_params` -> `common_params` -> loader -> `qwen4exp` arch.
- Graph: PLE gather moved host-side into `set_input()` (no custom op needed). The table
  never becomes a tensor, so it is absent from the graph and the `CPU_Mapped` buffer.
- A/B script: `prompts_perf/ple_direct_io.bat`, smoke: `prompts_perf/ple_smoke.bat`,
  greedy output-compare: `prompts_perf/ple_cmp.bat` (mmap and direct-io text identical),
  RAM sampler: `prompts_perf/ple_mem.ps1`.

## Windows pitfall (must keep)
Each I/O thread needs its **own** `CreateFileA(..., FILE_FLAG_OVERLAPPED)` handle
(`ple_thread_handle` in `ggml-ple.cpp`). A handle carries one internal completion event:
concurrent overlapped reads on a shared handle can return TRUE with `read == 0` and
`GetLastError() == 997` (ERROR_IO_PENDING), which reads as a completed short read and
leaves a pending kernel write into freed memory (heap corruption). Always call
`GetOverlappedResult(..., TRUE)` unless the byte count is already final.
Probe: `C:\Users\walakp\AppData\Local\Temp\opencode\ple_probe.cpp` (1/8/32/64/128 threads, 672 random rows, 0 failures).

## Results (50k prompt, no MTP, Vulkan1)
| Config | PP t/s | TG t/s | Host model buffer |
|--------|--------|--------|-------------------|
| `mmap` baseline | 77.2 | 7.3 | 27465 MiB (CPU_Mapped) |
| `direct-io` 180 MB cache, 64 threads | 76.0 | 7.3 | 0 MiB |
| `direct-io` 1024 MB cache, 64 threads | 76.4 | 7.3 | 0 MiB |

- Memory goal hit: the 27.4 GB `CPU_Mapped` buffer is gone (`Host model = 0` in the
  memory breakdown). Process peak private is the same for both backends because the
  Radeon 760M iGPU model buffer (~27.5 GB) lives in host RAM either way, and the mmap
  path only ever touched a small part of its lazy mapping.
- Perf is on par with mmap (+/-1.5%); cache size 180 vs 1024 MB made no measurable
  difference on this workload (random 320M-row lookups, poor locality).

### Design note (v1 deviation from plan)
Instead of a `ggml_custom_4d` op, the direct-io path dequantizes the gathered rows on the
host in `llm_graph_input_qwen4exp_ple::set_input()` and writes them straight into an F32
graph input tensor (`emb`). This is simpler, avoids a graph node, and achieves the same
goal (PLE out of the graph / compute buffer). A custom op can come later if needed.

## Target Metrics (from comparison)
- TG t/s: 5.4 → 7.2 (+33%)
- `sched_reserve` Vulkan1: 1128 → ~3107 MiB (honest compute buffer)
- PLE memory overhead: 27 GB mapped → ~250 MB (cache + threads)

---

## Phase 1: Core PLE Loader Library

### 1.1 Create `ggml/src/ggml-ple.{h,cpp}`
- [ ] `ple_loader` struct definition
- [ ] `ple_loader_init(path, n_rows, row_size, cache_mb, n_threads)` — mmap file, init LRU cache, spawn thread pool
- [ ] `ple_get_rows(ple_handle, rows[], n_rows, dst_buffer)` — batch gather via `pread`/thread pool, write contiguous `dst_buffer`
- [ ] `ple_loader_free(ple_handle)` — shutdown threads, unmap, free cache
- [ ] Windows: use `ReadFile` + `OVERLAPPED` for async I/O; Linux: `pread`/`io_uring` stub

### 1.2 LRU Row Cache
- [ ] Key: row index (uint32), Value: `std::vector<uint8_t>` (row_size bytes)
- [ ] Capacity: `cache_mb * 1024 * 1024 / row_size` entries
- [ ] Thread-safe: `std::shared_mutex` or lock-free (start with mutex)
- [ ] On miss: submit `pread` to thread pool, block caller until ready

### 1.3 Thread Pool
- [ ] Fixed-size (`n_threads`), work-stealing queue
- [ ] Task: `{ row_index, output_ptr }` → `pread` → copy to `output_ptr` → notify
- [ ] Graceful shutdown on `ple_loader_free`

---

## Phase 2: Integration into llama.cpp

### 2.1 Extend `llama_model_loader_params` (common/llama.h)
```cpp
enum llama_ple_backend { LLAMA_PLE_MMAP, LLAMA_PLE_DIRECT_IO };

struct llama_model_loader_params {
    // ...
    llama_ple_backend ple_backend = LLAMA_PLE_MMAP;
    size_t ple_cache_mb = 180;
    int ple_io_threads = 64;
};
```

### 2.2 CLI Flags (common/common-args.cpp)
- [ ] `--ple-backend mmap|direct-io`
- [ ] `--ple-cache-mb <N>`
- [ ] `--ple-io-threads <N>`
- [ ] Env fallbacks: `LLAMA_PLE_BACKEND`, `LLAMA_PLE_CACHE_MB`, `LLAMA_PLE_IO_THREADS`

### 2.3 Model Loader Hook (common/llama-model-loader.cpp)
- [ ] Detect PLE file (existing `--model-ple` logic)
- [ ] If `params.ple_backend == LLAMA_PLE_DIRECT_IO`:
    - [ ] Call `ple_loader_init` → store `ple_handle` in `llama_model`
    - [ ] **Do not** create `per_layer_token_embd.weight` tensor
- [ ] Else: current `CPU_Mapped` tensor path

### 2.4 Model Struct (src/llama.h)
```cpp
struct llama_model {
    // ...
    ple_loader *ple_handle = nullptr;  // only for direct-io backend
    bool ple_is_direct_io = false;
};
```

---

## Phase 3: Graph Op Replacement

### 3.1 Custom PLE Lookup Op (src/models/qwen4exp.cpp)
Current (line ~1415):
```cpp
ggml_tensor *ple_rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
```

Replace with:
```cpp
if (model.ple_is_direct_io) {
    // Custom op: callback into ple_get_rows
    struct ple_lookup_params { ple_loader *pl; ggml_tensor *rows; };
    ple_lookup_params *params = new ple_lookup_params{model.ple_handle, rows};
    ple_rows = ggml_custom_op(ctx0, params, ple_lookup_custom_op);
} else {
    ple_rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
}
```

### 3.2 Custom Op Implementation
- [ ] `ple_lookup_custom_op` struct with `eval` callback
- [ ] `eval`: extract `rows` tensor data (int32[]), allocate output tensor, call `ple_get_rows`, set output tensor data
- [ ] Output tensor: `GGML_TYPE_IQ4_NL` (or whatever PLE row type is), shape `[n_rows, row_size]`

### 3.3 Cleanup
- [ ] Free `ple_lookup_params` in op destructor
- [ ] Ensure `ple_loader_free` called in `llama_model_free`

---

## Phase 4: Build & Test

### 4.1 Build System
- [ ] Add `ggml-ple.cpp` to `build_inc.bat` / CMakeLists.txt
- [ ] Link `ple_loader` into `llama-cli` and `llama-server`

### 4.2 Smoke Test
- [ ] Run with `--ple-backend direct-io --ple-cache-mb 180 --ple-io-threads 64`
- [ ] Verify: no `per_layer_token_embd.weight` tensor in logs
- [ ] Verify: `sched_reserve` Vulkan1 ~3107 MiB
- [ ] Verify: TG t/s ~7.2 (no MTP)

### 4.3 Benchmark Matrix
| Config | PP t/s | TG t/s | sched_reserve (Vulkan1) |
|--------|--------|--------|------------------------|
| `--ple-backend mmap` (baseline) | 54.0 | 6.26 | 1128 MiB |
| `--ple-backend direct-io --ple-cache-mb 180` | ? | ? | ? |
| `--ple-backend direct-io --ple-cache-mb 512` | ? | ? | ? |
| `--ple-backend direct-io --ple-cache-mb 180 --ple-io-threads 32` | ? | ? | ? |

### 4.4 Stress Tests
- [ ] Long context (85k) + PLE: verify no OOM, no cache thrash
- [ ] Concurrent requests (server mode): verify thread pool scales
- [ ] Cold start vs warm: measure first-token latency

---

## Phase 5: Polish

### 5.1 Documentation
- [ ] Update `docs/pp-dev.md` with `--ple-backend` usage
- [ ] Add tuning guide for `cache_mb` / `io_threads`

### 5.2 Fallbacks & Safety
- [ ] Auto-fallback to `mmap` if `direct-io` init fails (log warning)
- [ ] Validate PLE file format on init (magic, row_size, n_rows)

### 5.3 Future: Custom Op Registration (ggml-level)
- [ ] Register `GGML_OP_PLE_LOOKUP` in ggml proper (cleaner than `ggml_custom_op`)
- [ ] Backend-specific kernels (Vulkan/CPU/CUDA) for zero-copy

---

## File Map

| File | Purpose |
|------|---------|
| `ggml/src/ggml-ple.h` | Public API |
| `ggml/src/ggml-ple.cpp` | Implementation |
| `common/llama.h` | `llama_model_loader_params`, `llama_model` extension |
| `common/llama-model-loader.cpp` | PLE load dispatch |
| `common/common-args.cpp` | CLI flags |
| `src/llama.h` | `ple_handle` in model |
| `src/models/qwen4exp.cpp` | Custom op insertion |
| `build_inc.bat` / `CMakeLists.txt` | Build integration |

---

## Start Order
1. `ggml/src/ggml-ple.{h,cpp}` — standalone, testable in isolation
2. `common/llama.h` + `common/llama-model-loader.cpp` — wire params + init
3. `src/models/qwen4exp.cpp` — custom op replacement
4. `common/common-args.cpp` — CLI flags
5. Build + bench
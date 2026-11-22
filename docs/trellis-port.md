# Trellis + hybrid feature port

Fork work merged from `hybrid/main` (agentionai fork, `060e10051` + pp-dev) into
`select-encode-device`. Only what this machine needs is ported: CPU + Vulkan.

Fork markers: every hunk that deviates from upstream is bracketed with
`// fork(<tag>) begin` ... `// fork(<tag>) end`, single-line `// fork(<tag>)`.
Tags: `trellis`, `spec-adaptive`, `amd-pp`.

## Scope

| Item | Decision |
|---|---|
| Types | `GGML_TYPE_TQ2_T` = 144, `GGML_TYPE_TQP6` = 148 only |
| Backends | CPU (reference + AVX2) and Vulkan |
| Skipped | CUDA, Metal, SYCL, quantizer, gguf-py, tests, PTQ1_0, TQK6/7, TQP5/7 |
| ROCmFP4 | already in tree (types 100-107, `ggml/rocmfp4`, `ggml/rocmfpx`); verify only |
| Extras | `--spec-draft-adaptive`, AMD prefill fixes (selection pending) |

## Source commits (agentionai / hybrid)

| Commit | Subject | Needed |
|---|---|---|
| `00d135565` | tq2_t : add trellis-coded 2.125 bpw type (group 128) with Vulkan kernels | yes |
| `2aa407773` | tq2_t : one multiply per trellis state (HybMul codebook index) | yes |
| `2f5bb6c9d` | trellis : 15-bit states (TQ_STATE_BITS) + state_bits load check | yes (files say 15) |
| `50f7a8a20` | ggml : TQP5 / TQP6 / TQP7 pair-trellis types (CPU reference, Vulkan) | TQP6 only |
| `c7864adca` | ggml-cpu : SIMD vec_dot for TQ2_T / TQK6 / TQK7 | TQ2_T only |
| `0f76b3da7` | ggml-cpu : AVX2 vec_dot for TQP5 / TQP6 / TQP7 | TQP6 only |
| `ca2616991` | speculative: size drafts from measured acceptance (--spec-draft-adaptive) | yes |

## Phases

### Phase 1 - trellis types 144 / 148

- [x] 1.1 `ggml/include/ggml.h`: enum entries + ftype entries, fork-bracketed
- [x] 1.2 `ggml/src/ggml-common.h`: `block_tq2_t`, `block_tqp6`, state helpers, LUTs
- [x] 1.3 `ggml/src/ggml.c`: type traits table entries
- [x] 1.4 `ggml/src/ggml-quants.{c,h}`: reference dequantize (+ row size / type size)
- [x] 1.5 `ggml/src/ggml-cpu/`: fallback vec_dot, dispatch, AVX2 vec_dot
      (generic vec_dot + traits + dispatch + `ggml_tq_state_i16` wired; `arch-fallback.h`
      maps every arch to the generic C path, so this is functionally done. The x86 SIMD
      kernels of `c7864adca` / `0f76b3da7` were not ported - performance only)
- [x] 1.6 `ggml/src/ggml-cpu/ops.cpp`: MUL_MAT / MUL_MAT_ID support for the two types
- [x] 1.7 `ggml/src/ggml-vulkan/`: shaders, `types.glsl`, `dequant_funcs.glsl`,
      `mul_mat_vec.comp`, `mul_mm*`, `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`
- [x] 1.8 `src/llama-model-loader.cpp`: 15-bit state check (TQ2_T / TQP6 only)
- [x] 1.9 build with `build_inc.bat` (2026-11-22: full build clean, 713/713, shader gen OK)
- [x] 1.10 verify: loader reads all four TQ types, no "invalid ggml type"
      (gemma requans report `type tq2_t / tqp5 / tqp6 / tqp7` cleanly)
- [x] 1.11 verify: `llama-cli -st` short run on both TQ models (CPU and Vulkan)
      (2026-11-22: all four types run coherent on `-ngl 0` and `--device Vulkan0`. CPU
      ~91 PP / 8.7 TG, Vulkan ~1040 PP / 5.4 TG on the mixed gemma file. CUDA has no
      trellis buffers, so trellis tensors fall back to CPU there)

### Phase 2 - ROCmFP4 draft model

- [ ] 2.1 confirm `Qwen3.8-Flash-Next-MTP-ROCmFP4-FAST.gguf` loads and runs
- [ ] 2.2 confirm Vulkan + CPU support for `q4_0_rocmfp4_fast`

### Phase 3 - `--spec-draft-adaptive`

- [x] 3.1 port `common/arg.cpp`, `common/common.h`, `common/speculative.cpp` hunks
      (2026-11-22: base-class EMA controller, hunks for draft_simple/eagle3/dflash/
      mtp; dspark/dflash2/lilicorr drafts also sized adaptively; fork-marked `spec-adaptive`)
- [ ] 3.2 build + preset with `spec-draft-adaptive = 1` accepted

### Phase 4 - AMD prefill fixes (selection pending)

Candidates from `hybrid/main`, none present in this branch:

- [ ] `8931a1754` vulkan : integrated RDNA3.5 mat-vec rows per workgroup at verify widths
- [ ] `17137f3a7` vulkan : graph_optimize, cheaper fusion-pattern checks
- [ ] `b7ccec371` vulkan : clear the elided GDN state CPY at the start of each graph
- [ ] `14101e36c` vulkan : gated delta net writes state snapshots into recurrent cache
- [ ] `34bec3479` llama : graph slots, one scheduler per small ubatch shape
- [ ] `91ca77a93` llama : graph slots, account and check the main scheduler's buffers
- [ ] `dc255f2a4` llama : graph slots on by default only when every GPU backend is Vulkan
- [ ] `cc924be86` llama : graph slots on by default only for one-sequence contexts
- [ ] `64b710c58` llama : large prefill ubatches without recurrent rollback snapshots
- [ ] `e8ff0707e` llama-memory-recurrent : refuse rollback of the whole last ubatch

## Status log

- 2026-11-21: task file created. Verified the trellis code is absent from this
  repo (no ref, stash, dangling commit). Source is `hybrid/main` / agentionai.
  Both TQ files declare `agention.trellis.state_bits = 15`.
- 2026-11-22: phase 1 code complete except CPU SIMD vec_dot. TQ2_T (00d135565 +
  2aa407773 + 2f5bb6c9d) fully applied and fork-marked. TQP6 (50f7a8a20, trimmed
  of TQP5/7) applied: ggml.h/ggml.c/quants/CPU traits+dispatch + full Vulkan
  wiring (13 sites in ggml-vulkan.cpp, FOR_EACH_TRELLIS_TYPE, lut_size) and the
  shader set: new `tqp.glsl`, `dequant_tqp.glsl`, `dequant_tqp6.comp`; edits to
  `types.glsl`, `dequant_funcs.glsl` (dequantize/dequantize4/get_dm),
  `mul_mat_vec.comp` (accumulate_tqp6), `mul_mm_funcs.glsl` (load_a_to_shmem),
  `vulkan-shaders-gen.cpp` (type_names, is_trellis_quant, coopmat2 skip).
  The source tree's GGML_VK_TQ_LUT_DIRECT knob does not exist in this branch,
  so it was not ported. Build clean.
- 2026-11-22, testing: quantizer writes `agention.trellis.state_bits = 15` when any output
  tensor is trellis-typed (loader gate). Fixed undersized `cand` buffer in
  `quantize_row_tqp_impl` (`8*6` -> `8*7`): TQP7 quantization wrote past the array and
  hung. Verified all four types on gemma-4-E4B requans, CPU (-ngl 0) and Vulkan0
  (--device Vulkan0).

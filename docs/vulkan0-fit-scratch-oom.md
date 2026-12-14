# Vulkan0 OOM: fit does not count backend scratch

Investigates the `ErrorOutOfDeviceMemory` in `d:/sandbox/inside/llama.log` for preset
`[Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0_Vulkan0]`, reproduced on Dec 9.

## Symptom

The session dies during the first prefill, at a *small* allocation:

    ggml_vulkan: Device memory allocation of size 2621440 failed.
    ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory
    srv update_slots: decode() failed
    slot release: stop processing: n_tokens = 2048

Nearby log lines (a 112 MiB context checkpoint, a 49.9 MiB sync staging buffer) looked
like the cause but are not.

## Reproduction

Two bats, same flags as the preset (`-dev Vulkan0 -lzm on -fitt 250MB`, `-fa on`,
`-ctk q5_1 -ctv q5_1`, `-c 85000`, ub 2048):

- `prompts_perf/repro_oom_vulkan0_cli.bat` - llama-cli -st, faster
- `prompts_perf/repro_oom_vulkan0.bat` - llama-server, needed only to reproduce the
  checkpoint path seen in the original log

Environment used: `GGML_VK_MEMORY_LOGGER=1` (prints every Vulkan buffer allocation to
stderr), `GGML_VK_PP_DEV_PROFILE=1`. Overridable: `FIT=`, `UB=`, `PFILE=`.

Server run, first request, fails at 2048 tokens:

    device total 4.70 GiB
    +800.00 MiB device   ggml_vk_preallocate_buffers(x_size: 838860800)  -> 5.48 GiB
    Device memory allocation of size 167772160 failed                    (y_size, 160 MiB)
    pp-dev mem: Vulkan0 alloc fail heap 0 used 5716.2 / 5920.0 MiB (97%)
    pp-dev mem: Vulkan0 alloc fail heap 0 over budget (5716.2 > 5152.0 MiB)

The size in the original log, 2621440, is the same family: the `split_k` scratch of
`ggml_vk_preallocate_buffers`.

## Root cause

`ggml_vk_preallocate_buffers` allocates four private scratch buffers per backend context:

| buffer | size here | when allocated |
| --- | --- | --- |
| `prealloc_x` | 800 MiB | lazily, inside `ggml_vk_build_graph` |
| `prealloc_y` | 5 MiB at 4.8k tokens, 160 MiB at 14.6k | same |
| `prealloc_split_k` | 2.5 MiB | same |
| `prealloc_add_rms_partials` | small | same |

They are allocated after `common_fit_params` has finished, and the fit counts only model,
context and scheduler compute buffers. Fit reported:

    Vulkan0: 23 layers, 4813 MiB used, 264 MiB free

then the backend needed ~965 MiB more than that. `ggml_backend_sched_reserve` sizes only
the gallocr buffers; the Vulkan backend has no `graph_reserve` and learns the scratch
sizes only when it builds a real prefill graph.

Consequence on a 6 GiB card: usage goes ~300-560 MiB over the WDDM budget (5152 MiB for
this device), the driver spills, and either the next allocation fails or prefill crawls.
That crawl is the "GPU at 100%, no output" case, and matches
`slow ubatch: 561 tokens ... submit = 494994 ms` in the original log.

## What is not the cause

- **Sync staging reclaim** (`ggml_vk_pp_dev_reclaim_staging`): no "freed ... sync staging
  buffer" line appeared; the staging buffers live only 2-4 MiB each and are rebuilt per
  transfer. The reclaim/retry is harmless but does not address this OOM.
- **Context checkpoint** (112 MiB) and the 49.9 MiB staging line: they sit next to the
  failure in time only. The server reproduces the OOM before any checkpoint exists.
- **pp-dev copy profile lines**: unrelated (copy count is 0 in these runs).

## ub is not the lever

`UB=1024` was tested: `prealloc_size_x` stayed at exactly `838860800`, so it is
shape-bound (weight/tensor geometry), not ubatch-bound. Fit reacted by placing 6 more
layers on the GPU (29 layers, 4758 MiB), which is again over budget, so it still spilled.

## Fit target does remove the crash

`FIT=1300MB`: fit chose 13 layers, 3698 MiB used, 1379 MiB free, no OOM path. The cost is
10 layers on the CPU, which is why this is not considered a fix.

Note that fit accounting does not create memory. Reserving ~965 MiB for scratch moves this
preset from 23 to roughly 13-15 GPU layers. Prefill performance has to come from pp-dev or
a larger card.

## Fix (implemented)

The fit now counts the scratch. `llama_context::sched_reserve` fills `backend_buf_exp_size`
through `ggml_backend_sched_reserve_size`, and `llama_context::memory_breakdown` reports that
same array as the `compute` column when the model has no allocated weights, which is exactly
the mode fit measures in. A fork hook adds the backend's private scratch to that array.

- `ggml_backend_vk_estimate_scratch(backend, gf, out)` walks a graph and sizes `prealloc_x`
  and `prealloc_y` with the same decisions the matmul handlers use: the B type comes from
  `ggml_vk_mul_mat_b_type`, the need to dequantize A from a missing entry in
  `pipeline_matmul` (or a non-contiguous `src0`), and then the size is the element count times
  two bytes. Nothing is allocated and no command buffer is touched, so it is safe to call
  outside graph building. It is reached through `ggml_backend_reg_get_proc_address`, so the
  llama library does not link against the Vulkan backend.
- `llama_pp_dev::add_reserved_scratch` calls it for every backend of the context and adds the
  result to `backend_buf_exp_size`. `GGML_VK_SCRATCH_ESTIMATE=0` turns it off.

Measured (`llama-fit-params -v`, `-dev Vulkan0`, 2048-token reserve):

| model | estimate | actual from the run |
| --- | --- | --- |
| Qwen3.8-Flash TQ3_0 + PLE | x 800.00 MiB, y 320.00 MiB | `prealloc_size_x` 800 MiB (838860800), `prealloc_size_y` 160 MiB at 14.6k tokens |
| gemma-4-E4B Q2_K_XL | x 0.00 MiB, y 10.00 MiB | no dequant needed, Q2_K has a matmul pipeline |

`x` matches the observed value exactly. `y` is rounded up to a power of two that is at least
32, so it is up to 2x the real size; that direction is the safe one. `prealloc_split_k`
(2.5 MiB) and `prealloc_add_rms_partials` are not estimated, and neither is the `prealloc_x`
use in the flash-attention KV dequant and the conv transpose paths; both were below the
matmul term in every run measured here.

Effect on the preset with `-fit-target 250MB`: fit placed 4 layers before, 0 layers with the
estimate. Fit accounting does not create memory, so the layers it stops placing were the ones
that did not fit in the first place.

## Fix options considered

1. Size the scratch during reserve by building the graph without submitting. Rejected: the
   no-alloc path that fit uses has no valid tensor data, and a fake buffer mode would have to
   touch every op handler.
2. Measured margin stopgap. Emit the measured scratch need (visible with
   `GGML_VK_MEMORY_LOGGER=1`) and subtract a user-supplied margin in fit. Cheap, safe, but
   manual and only as good as the last run's number.

## TG/PP for Vulkan0

Measured on `select-encode-device` with the discrete-GPU host buffer fix, Dec 10. Model
`Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0-noPLE` + PLE shard, `-lzm on --load-mode none`,
`-fa on -ctk q5_1 -ctv q5_1 -c 85000 -b 2048 -ub 2048`, `-st --seed 42 -t 6 -tb 6`.
Bats: `prompts_perf/measure_vulkan0_preset.bat`, `prompts_perf/measure_ppdev_preset.bat`.

Resident preset (`-dev Vulkan0 -fitt 1300MB`): fit picks 13 of 49 layers, 3698 MiB used,
1379 MiB free.

| prompt | PP | TG |
| --- | --- | --- |
| 353 tokens, one ubatch | 286.1 s, 1.23 t/s | 0.72 t/s |
| 5000 tokens, 2048-token ubatch | first ubatch not done after 9 min, killed | |

pp-dev preset (`-dev Vulkan1 --pp-dev Vulkan0 -fitt 250MB`, 13 layers on Vulkan0):

| prompt | PP | TG |
| --- | --- | --- |
| 353 tokens | 18.3 s, 19.2 t/s | 7.3 t/s |
| 19692 tokens | 171.0 s, 115.2 t/s | 6.7 t/s |

So the resident preset crawls, while the pp-dev preset runs the same 13 layers at 115 t/s. The
pp-dev copies run at 8.7 GB/s (`pp-dev copy:` lines), so the transfer is at bus speed and the
rest of the prefill is compute on the 4050.

## The resident preset does not reproduce its own numbers

`prompts_perf/v0_nohostbuf_20k.log` (Dec 9, llama-server, same model, same flags, same fit
result: 13 layers, 3698 MiB used, 1379 MiB free) reached 156.31 t/s at 19692 tokens, with the
first 42-token ubatch at 8.24 s. Today the same preset does not finish a single 2048-token
ubatch in nine minutes, and the 353-token ubatch takes 286 s.

The fit projection, free memory and buffer layout are identical in both logs, so placement is
not the difference. Two candidates remain, neither verified:

- 26.2 GiB of weights sit in pageable memory and are read again on every ubatch
  (`--load-mode none`, CPU_Mapped 27.5 GiB). Model plus PLE shard are 58 GiB against 63 GiB of
  system RAM, so the page cache cannot hold both and the reads fall through to the disk.
- llama-server and llama-cli differ in how the prompt is fed (the server chunked 2048-token
  ubatches after a 42-token warmup, the cli sends one ubatch of up to `-b`).

A repeat needs `GGML_VK_MEMORY_LOGGER=1` and a page-cache check (`Task Manager` memory, or
reading the file first) to tell the two apart. Until then, treat the resident preset as
unusable and run Vulkan0 as the pp-dev prefill device.

## Dec 11: the 13 layer placement does not reproduce

Same model and flags, `-ngl 13 --load-mode none`: the load fails before prefill.

    pp-dev mem: Vulkan0 alloc fail heap 0 used 5739.5 / 5920.0 MiB (97%)
    failed to allocate Vulkan0 buffer of size 908192512

A placed layer costs ~561 MiB, not the ~153 MiB that the 1986 MiB / 13 layer line implies. The
only tensor with lazy read is `per_layer_token_embd.weight` (`lazy read enabled` appears once in
the log). Fit accounting agrees: 7517 MiB of weights for 13 layers.

Fit at a 1300MB target now places 0 layers (3342 MiB used, 1807 MiB free with
`GGML_VK_SCRATCH_ESTIMATE=0`; 4462 MiB used with the estimate on), not 13. A fitted run with
`--load-mode mmap` placed 1 layer and did not finish a 353-token prompt in 7 minutes.

So Vulkan0 alone holds only a few of the 49 layers on this card, and 13 layers was never what
made the preset usable. Bats: `prompts_perf/run_tq3_vulkan0.bat` (fit, mmap),
`prompts_perf/v0_mmap/ngl13_none.log` (forced 13 layers).

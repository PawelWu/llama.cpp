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

## Fix options

1. Size the scratch during reserve (real fix). `llama_context::graph_reserve` builds the
   ggml graph and calls `ggml_backend_dev_graph_preprocess(dev, gf)` for every backend,
   also during reserve. A Vulkan implementation can compute the prealloc sizes there and
   allocate the buffers at reserve. The fit then needs to count them: either report the
   scratch as a per-device component of the memory breakdown, or use the free-memory delta
   around context creation. The sizing pass lives in upstream-owned `ggml-vulkan.cpp` and
   must be bracketed (`fork(instrument)`); reusing `ggml_vk_build_graph` without submitting
   is the fragile part.
2. Measured margin stopgap. Emit the measured scratch need (already visible with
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

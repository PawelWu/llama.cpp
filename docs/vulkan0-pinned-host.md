# Vulkan0-only prefill crawl: CPU-resident weights in the dGPU host-visible buffer

Investigation of `d:/sandbox/inside/llama.log` (Dec 9) with preset
`[Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0_Vulkan0]` (`-dev Vulkan0`, `-fitt 1250MB`,
`-lzm on`, `--load-mode none`). Related: [vulkan0-fit-scratch-oom.md](vulkan0-fit-scratch-oom.md).

## What was actually run for "Vulkan0 only"

Two different things share that name, and they behave differently:

- Working reference session (analyzed in `realloc.md` section 12): preset
  `[Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0_Vulkan0]`, `-dev Vulkan0`, 53,462-token prompt,
  ub 2048. Prefill 468.66 s = 114 t/s, decode 140 ms/token. That run used `fitt 250MB`,
  so fit chose 23 layers on the card (4813 MiB used) and it went over the WDDM budget
  (`slow ubatch ... submit = 494994 ms` appears in the same log family).
- Reproduction bats from the OOM note: `prompts_perf/repro_oom_vulkan0.bat` and
  `repro_oom_vulkan0_cli.bat` (they default to `FIT=250MB`, `GGML_VK_MEMORY_LOGGER=1`,
  `GGML_VK_PP_DEV_PROFILE=1`). `FIT=1300MB` was the crash-free variant: fit chose 13
  layers, 3698 MiB used, 1379 MiB free.

Nothing else was done. No special flag makes `-dev Vulkan0` work well; it is the loader
that decides where the remaining 36 layers live.

## Current symptom, measured

`prompts_perf/probe_v0_hostbuf.bat`, preset flags with `-fitt 1250MB`, 2 KB prompt
(42 prompt tokens), `-n 0`:

```text
0.45.684 llama_context:   Vulkan_Host output buffer size = 0.95 MiB
0.45.776 llama_kv_cache:        CPU KV buffer size = 561.94 MiB
0.46.052 llama_kv_cache:    Vulkan0 KV buffer size = 187.31 MiB
0.46.281 sched_reserve:    Vulkan0 compute buffer size = 1448.80 MiB
0.49.579 synchronize: slow step: 3290 ms (n_queued_tokens = 2)
9.27.397 prompt processing, n_tokens = 42, t = 516.17 s / 0.08 tokens per second
```

42 tokens took 516 s. 49 layers, so ~10.5 s per layer, and the cost does not depend on
the token count: the 2-token warmup step already costs 3.3 s. That is weight traffic, not
compute. With 2048-token ubatches the same per-layer cost is paid, which is the "no
progress" wall.

Model placement from the same log:

```text
load_tensors: offloaded 13/49 layers to GPU
load_tensors:      Vulkan0 model buffer size =  1986.14 MiB
load_tensors:  Vulkan_Host model buffer size = 26208.59 MiB
load_tensors:   CPU_Mapped model buffer size = 27465.95 MiB   <- the lazy PLE shard
```

The PLE shard is mmap'd and read on demand (this is correct, it stays on disk). The
main model's non-GPU part, 25.6 GiB, goes to `Vulkan_Host`.

## Cause

`Vulkan_Host` is not ordinary RAM. `ggml_backend_vk_device_get_host_buffer_type()`
returns the global pinned type for a discrete GPU, and that type allocates through
`ggml_vk_host_malloc()`. With `vk_instance.multi_device == false` (the default; host
buffer import needs `VK_EXT_external_memory_host` usable on more than one device),
`ggml_vk_host_malloc()` takes this branch:

```text
// ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp, ggml_vk_host_malloc
vk_device dev0 = ggml_vk_get_device(0);
buf = ggml_vk_create_buffer(dev0, size,
    { eHostVisible | eHostCoherent | eHostCached,
      eHostVisible | eHostCoherent });
```

So with `-dev Vulkan0` the 25.6 GiB is a host-visible `VkDeviceMemory` allocation on the
RTX 4050. NVIDIA does not expose `eHostCached` for it, so the fallback type is
coherent-only, and the CPU reads it through the BAR window, uncached, at roughly
250 MiB / 10.5 s = ~70 MB/s. Every ubatch streams the 25.6 GiB of CPU-layer weights over
that path, which is the whole prefill.

With `-dev Vulkan1` the same 27.5 GiB is allocated by the per-device host buffer type on
the iGPU (`Vulkan1_Host`). That memory is UMA system RAM, so CPU reads are local RAM
speed and prefill reaches 100-130 t/s even though the same layers run on the CPU. This
is why the `_NOMTP` preset (Vulkan1 model device plus `--pp-dev Vulkan0`) is fast and the
`_Vulkan0` preset is not.

Side note, it also explains the earlier "Vulkan0 was fine at 114 t/s": that session ran
23 layers on the card instead of 13, and its host-buffer placement is not recorded.
Re-measure before trusting that number.

## Not the cause

- `--pp-dev`: not set in this preset, and the profile lines show 0 cross-device bytes.
- Fit / 1250MB: it only moves layers, it does not change where the CPU weights live.
  The 13-layer choice is correct given 1250 MiB free is required.
- The `pp-dev sync:` lines: `GGML_VK_PP_DEV_PROFILE=1` is set in this shell; the
  instrumentation only records timings, it adds no waits.
- Realloc: `realloc cost = 2-5 ms` per event, irrelevant at 516 s.
- The sync staging buffer: 2-4 MiB per transfer, not this.

## Fix (implemented)

`ggml_backend_vk_device_get_host_buffer_type()` now returns `nullptr` for a discrete
device instead of the global pinned type, bracketed `// fork(alloc)`:

```cpp
if (device->uma) {
    return &device->host_buffer_type;
}
return nullptr;
```

All callers already tolerate a null host buffer type (`make_cpu_buft_list`, the scheduler
CPU buft choice, the output buffer, the model loader staging path and the MoE cache each
check for it), and the fork already had `ggml_backend_buft_is_host` guards there. The type
itself is untouched, so integrated GPUs keep the in-place host buffer they rely on.

Side effects to know about:

- This changes every discrete Vulkan device, not only this model. A discrete device no
  longer has a pinned host buffer to offer, so `--no-host` is now the default for them.
- The type is not reachable through `-ot` either way: the override parser only registers
  each device's default buffer type, so there is no name to opt back in with.

## Measurements after the fix

Same binary, `-dev Vulkan0 -fitt 1250MB`, 13/49 layers on the 4050:

```text
load_tensors:          CPU model buffer size = 26208.59 MiB   <- pageable RAM now
load_tensors:      Vulkan0 model buffer size =  1986.14 MiB
load_tensors:   CPU_Mapped model buffer size = 27465.95 MiB
```

353-token prompt, one 307-token ubatch: prompt eval 22.65 s total, the first 42-token
ubatch 8.37 s (was 516.17 s before the fix).

`prompt_20000.txt`, `-n 32`:

```text
prompt eval time = 125979.70 ms / 19692 tokens (6.40 ms per token, 156.31 tokens per second)
       eval time =  37113.02 ms /    32 tokens (1197.19 ms per token, 0.84 tokens per second)
```

156 t/s prefill with no cross-device copies, against 119.9 t/s for the `--pp-dev Vulkan0`
preset at the same prompt size. Decode is slow because 36 of 49 layers run on the CPU; the
Vulkan0 preset has never been the decode preset (the `_NOMTP` path keeps the model on
Vulkan1).

`-fitt 250MB` (23 layers, 2843 MiB on the card) still hangs in the first ubatch with the
sync staging allocations, which is the pre-existing spill problem in
[vulkan0-fit-scratch-oom.md](vulkan0-fit-scratch-oom.md), not a result of this change.

## Other candidate fixes, not implemented

1. Keep the type but make `ggml_vk_host_malloc()` allocate CPU-pinned RAM (the
   `portable_aligned_malloc` path already used when `multi_device` is true) instead of a
   dGPU host-visible buffer. Keeps DMA-friendly uploads, needs a host-import or staging
   upload path.
2. `--no-host` was the cheap A/B for the first fix and is now the default on discrete
   devices.

## Comparison still needed

Same prompt, same binary, three legs (`prompts_perf/probe_v0_hostbuf.bat`):

| leg | config | status |
| --- | --- | --- |
| `vanilla` | `-dev Vulkan0 -fitt 1250MB` | 0.08 t/s before the fix (42 tokens / 516 s), 156 t/s after |
| `no_host` | `-dev Vulkan0 -fitt 1250MB --no-host` | now identical to `vanilla`, no longer needed |
| `pp_dev` | `-dev Vulkan1 --pp-dev Vulkan0 -fitt 250MB` | 119.9 t/s at 20k (earlier probe) |

Reference for the pp-dev leg from earlier probes on this model: 5k prompt 97-100 t/s,
20k prompt 119.9 t/s (164 s, 273.7 GiB of cross-device copies, 25.3 s wait + 6.9 s
memcpy, 19.7 percent of prefill).

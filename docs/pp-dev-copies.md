# Prefill device, CPU/host weights, and copy analysis

This note summarizes the findings from the `IQ1_M` / `Qwen3.8-Flash-Next` prefill and decode
experiments with:

- `-dev Vulkan1,Vulkan0`
- `-ot ".*=CPU"`
- `--pp-dev Vulkan0`
- optional `--pp-dev-resident`
- optional `GGML_VK_HOST_STAGE=1`

It is written as a practical reference for the current repo. The important files are listed at the
end.

## TL;DR

For the measured multi-device setup:

- `--pp-dev` only changes the scheduler target for prefill-sized weighted ops.
- Decode (`n_tokens < 32`) stays on the backend that owns the weights.
- `-ot ".*=CPU"` changes weight placement. It does not force KV cache, activations, state tensors,
  indexer tensors, or small graph inputs to CPU.
- The best PP speed was with `Vulkan0` resident:
  - `--pp-dev Vulkan0 --pp-dev-resident`
  - `GGML_VK_HOST_STAGE=1`
  - measured PP: about `188 tok/s`
  - measured TG: about `3.4 tok/s`
- The best idle-dGPU/TG config is usually:
  - `-dev Vulkan1`
  - `--pp-dev Vulkan0`
  - no `--pp-dev-resident`
  - `GGML_VK_HOST_STAGE=1`
  - measured PP: about `148-150 tok/s`
  - measured TG: about `5.2-5.3 tok/s`

## Command syntax traps

These forms are invalid or misleading:

```bat
--pp-dev CPU
```

`--pp-dev` parses through `parse_device_list` and rejects CPU as a pp device. Use an accelerator
device, for example:

```bat
--pp-dev Vulkan0
```

This form is invalid:

```bat
-ot CPU
```

`-ot` expects `pattern=buffer-type`. The correct form is:

```bat
-ot ".*=CPU"
```

Correct example:

```bat
-ot ".*=CPU" --pp-dev Vulkan0
```

## `-ot ".*=CPU"` placement

`-ot ".*=CPU"` is parsed into `llama_model_tensor_buft_override`. In the loader, tensors matching
the pattern are not forced to plain CPU memory immediately. They are passed through:

```text
select_weight_buft(..., buft_list_cpu)
```

`make_cpu_buft_list` builds an ordered CPU-fallback list roughly like:

1. accelerator buffer types
2. first available host buffer type from the active model devices
3. CPU extra buffer types, if enabled
4. plain CPU buffer type

So `-ot ".*=CPU"` means "prefer CPU-like placement", not always "plain CPU RAM buffer".

### Vulkan host buffer types

`ggml_backend_vk_device_get_host_buffer_type` has an important UMA vs discrete split:

- If the Vulkan device is UMA/integrated, it returns a per-device host buffer type, for example:

```text
Vulkan1_Host
```

- If the Vulkan device is discrete, it returns the global Vulkan host/pinned type, for example:

```text
Vulkan_Host
```

Device order in `-dev` matters because the first active device with a host buffer type is used in
the CPU fallback list.

For the tested setup, `-dev Vulkan1,Vulkan0` with Vulkan1 first usually puts host weights in a
Vulkan1 host buffer. This is useful because Vulkan1 can read those weights in place when ops run
there.

### mmap interaction

If mmap or lazy mmap is active, CPU overrides can end up in mapped file memory. Logs may show:

```text
CPU_Mapped ... MiB
```

The loader warns:

```text
tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance
```

For pinned host weight behavior, prefer:

```bat
--load-mode none
```

Avoid:

```bat
--load-mode mmap
```

when the goal is `-ot ".*=CPU"` plus `--pp-dev`.

## `--pp-dev` behavior

`--pp-dev` selects one scheduler target for prefill-sized work. The default threshold is:

```cpp
static constexpr uint32_t PP_BACKEND_MIN_BATCH = 32;
```

For batches with batch size at least 32:

- weighted ops can be forced to the pp backend
- Flash Attention can be forced to the pp backend
- RMS Norm can be forced to the pp backend

For smaller batches, especially decode (`n_tokens = 1`), the pp backend is disabled. Ops run on the
backend that owns the weights.

### Forcing rules

In `ggml/src/ggml-backend-pp-dev.cpp`:

- `ggml_backend_pp_dev_force_weighted_op`
  - applies to ops that read weights
  - requires `offload_op` support
  - copies weights into the pp backend compute buffer once per graph split

- `ggml_backend_pp_dev_force_flash_attn`
  - forces prefill-sized `FLASH_ATTN_EXT` to the pp backend

- `ggml_backend_pp_dev_force_rms_norm`
  - forces prefill-sized `RMS_NORM` to the pp backend
  - this avoids running norm on the input owner and then copying its output to pp consumers

`GGML_PP_NO_NORM` disables that RMS norm forcing for A/B testing:

```bat
set GGML_PP_NO_NORM=1
```

Note: this env var is presence-based. Any non-empty value is on, including:

```bat
set GGML_PP_NO_NORM=0
```

Use:

```bat
set GGML_PP_NO_NORM=
```

to remove it in `cmd.exe`.

### pp backend vs model device

`--pp-dev` does not necessarily add the pp device to model weights or KV cache placement.

In `src/llama-context.cpp`, if the pp backend is not already among `model.devices`, it is added to
the scheduler backend list only:

```text
model devices -> pp backend -> ACCEL -> CPU
```

This means:

- if `Vulkan0` is listed in `-dev`, it can own layers and KV cache
- if `Vulkan0` is only `--pp-dev`, it is a scheduler target only
- in that second case, it normally has no model weights and no KV cache

This is the reason `-dev Vulkan1 --pp-dev Vulkan0` can keep the dGPU mostly idle during TG.

## PP copy behavior

### Weight copies on PP

When `-ot ".*=CPU"` or host-buffer weights are used and `--pp-dev Vulkan0` is active, PP weight ops
are forced to `Vulkan0`. Weights are copied from their source buffer to the `Vulkan0` compute buffer
for the split.

Important:

- The copy cost is charged per graph split.
- High split counts mean more weight/activation copy traffic.
- The pp backend compute buffer can reuse copied weights inside the same reserved graph.
- If weights are already resident on the pp backend, those copies can be avoided.

### MoE expert copies

`llama_context::sched_copy_experts` is registered as a scheduler copy callback. For host weight
tensors, it can intercept copies.

For `MUL_MAT_ID` MoE weights:

- the expert id tensor is read before the split starts
- only experts used by the current batch are copied
- consecutive used experts are grouped and copied together

So for MoE models, `-ot ".*=CPU"` plus `--pp-dev` does not necessarily upload all experts every
prefill batch. It tends to upload used experts, although total traffic can still be large.

### KV, state, and activations

`-ot ".*=CPU"` changes weights. It does not remove GPU placement for:

- KV cache buffers
- K/Q/V views
- cache index tensors
- state tensors
- activations
- small graph inputs
- indexer tensors

The logs showed GPU-side activity during TG because KV/state/indexer tensors remain on Vulkan
devices. For example, names like:

```text
cache_idx_k_l...
indexer_pool_k...
```

are not fixed by `-ot ".*=CPU"`.

### PP attention and KV copies

If Flash Attention is forced to the pp backend, the KV cache normally needs to be available on that
backend for the attention split. If KV is owned by another device, the scheduler copies KV/input
tensors into the pp backend compute buffer.

That means the minimum PP traffic is not only "weights":

- forced weight tensors or used MoE experts
- activations feeding the pp split
- KV inputs needed by forced attention
- norms/inputs needed by forced pp ops

## Decode behavior

Decode is not forced to the pp device because the batch is below the threshold.

This creates a common mismatch:

- weights are on CPU/host memory
- KV cache is on GPU
- decode ops run where weights live
- KV and activations may need to move between CPU/host and GPU

This can cause TG slowdowns. Do not combine host weights plus GPU KV cache unless the model and
device split are actually balanced.

## `GGML_VK_HOST_STAGE`

`GGML_VK_HOST_STAGE` affects Vulkan multi-device buffer copies.

When enabled:

- if the source Vulkan buffer is host-visible and host-cached, the CPU reads the mapped host pointer
  directly
- it avoids staging through a source-device GPU copy
- it can free the source device queue, which helps when several devices copy at once

It only applies when:

```text
source buffer has HostVisible and HostCached
```

Uncached UMA host-visible memory is slow to read back, around `100 MB/s` in the observed case, so
uncached sources are not eligible.

Enable:

```bat
set "GGML_VK_HOST_STAGE=1"
```

Disable:

```bat
set "GGML_VK_HOST_STAGE=0"
```

or remove:

```bat
set "GGML_VK_HOST_STAGE="
```

## Double buffering / pipeline parallelism

The scheduler has a `n_copies` mechanism for multiple copy slots, but it is disabled when
`--pp-dev` is used.

In `src/llama-context.cpp`, `pipeline_parallel` is enabled only when:

- more than one model device
- enough offloaded layers
- layer split mode
- K/Q/V offload enabled
- no tensor overrides
- no pp backend
- no MoE cache

Because `-ot ".*=CPU"` counts as tensor overrides, and `--pp-dev` sets `pp_backend`, pipeline
parallelism is normally `false` for these configs.

A manual double-buffer proposal is usually not the better optimization:

- if pp-device weights are non-resident, double buffering can require another copy slot holding a
  large amount of pp-backend weight state
- `--pp-dev-resident` is usually better because it keeps pp-owned weights in pp VRAM and avoids the
  per-split copy

## `--pp-dev-resident`

`--pp-dev-resident` builds resident tensor overrides before user overrides. It keeps weights of
layers assigned to the pp device in that device's own VRAM buffer type.

Important behavior:

- the resident overrides are inserted before user `-ot` overrides
- so pp-owned layers stay resident even if `-ot ".*=CPU"` is present
- if no layer is assigned to the pp device, it warns and keeps nothing resident

Therefore:

```bat
-dev Vulkan1 --pp-dev Vulkan0 --pp-dev-resident
```

will usually warn:

```text
no layer is assigned to device Vulkan0, no weights kept resident
```

because Vulkan0 is not in the model device list and owns no layers.

## Measured results

Measured on the `IQ1_M` sweep using `prompt_java20000.txt`.

| Config | PP tok/s | TG tok/s |
|---|---:|---:|
| no pp-dev | 89.07 | 5.17 |
| `--pp-dev Vulkan0` | 148.43 | 5.51 |
| `--pp-dev Vulkan0 --pp-dev-resident` | 155.28 | 4.44 |
| `--pp-dev Vulkan1` | 87.98 | 5.14 |
| `--pp-dev Vulkan1 --pp-dev-resident` | 78.78 | 5.15 |
| no pp-dev, `GGML_VK_HOST_STAGE=1` | 91.09 | 4.88 |
| `--pp-dev Vulkan0`, `GGML_VK_HOST_STAGE=1` | 169.29 | 5.28 |
| `--pp-dev Vulkan0 --pp-dev-resident`, `GGML_VK_HOST_STAGE=1` | 187.87 | 3.43 |
| `--pp-dev Vulkan1 --pp-dev-resident`, `GGML_VK_HOST_STAGE=1` | 76.68 | 5.29 |

Idle-TG validation:

```bat
set "GGML_VK_HOST_STAGE=1"
-ot ".*=CPU"
-dev Vulkan1
--pp-dev Vulkan0
```

Measured:

- PP: about `148-150 tok/s`
- TG: about `5.2-5.3 tok/s`
- `Vulkan0` mostly idle during TG

## Recommended configurations

### Best PP speed

Use when prompt processing matters most and TG speed is less important:

```bat
set "GGML_VK_HOST_STAGE=1"
set "GGML_ALLOC_HIGH_WATER=1"

-ot ".*=CPU"
-dev Vulkan1,Vulkan0
--pp-dev Vulkan0
--pp-dev-resident
-fitt 400MB
--load-mode none
```

Expected behavior:

- `Vulkan0` owns pp layers/weights in VRAM
- pp copies are reduced
- PP is fastest in the measured sweep
- TG is slower because more pp-device state and weight traffic are involved

### Balanced PP + TG

Use when PP should be fast but TG should remain reasonable:

```bat
set "GGML_VK_HOST_STAGE=1"
set "GGML_ALLOC_HIGH_WATER=1"

-ot ".*=CPU"
-dev Vulkan1,Vulkan0
--pp-dev Vulkan0
--load-mode none
```

Expected behavior:

- `Vulkan0` remains a model device and may stay active during TG
- PP benefits from host-stage copies
- measured PP: about `169 tok/s`
- measured TG: about `5.3 tok/s`

### Keep dGPU mostly idle during TG

Use when the goal is to wake the dGPU mainly for PP, not for normal decode:

```bat
set "GGML_VK_HOST_STAGE=1"
set "GGML_ALLOC_HIGH_WATER=1"

-ot ".*=CPU"
-dev Vulkan1
--pp-dev Vulkan0
--load-mode none
```

Expected behavior:

- model layers and KV cache are placed on `Vulkan1` plus CPU/host buffers
- `Vulkan0` is a pp scheduler target only
- `Vulkan0` is mostly idle during TG
- PP uses `Vulkan0` with copied host weights
- do not add `--pp-dev-resident` here unless `Vulkan0` is also in `-dev` and has assigned layers

## Share of prefill spent in the weight copies

`Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0` (noPLE) + PLE shard, `-dev Vulkan1 --pp-dev Vulkan0`,
`prompt_small.txt` (353 prompt tokens, one ubatch = 307 tokens), `-n 0`, build 13174:

| env | prompt eval | t/s |
| --- | --- | --- |
| none | 20.85 s | 16.7 |
| `GGML_VK_HOST_STAGE=1` | 16.13 s | 21.9 |
| `GGML_VK_HOST_STAGE=1 GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` | 19.84 s | 17.8 |

So the host-stage path is worth about 20 percent at this batch size, and the async transfer
queue is slower here: the copies are still blocking, so the extra semaphore round trip per
copy only adds cost. `slow ubatch: submit = 10.4 s` of the 16.1 s, the rest is graph build and
input copies.

About 12.2 GiB per ubatch move through the multi-device copy path (one full pass over the
model), at 5-6.5 GB/s. That is close to PCIe 4.0 x8 after counting the source read and the
destination write, so the copy is at the bus limit and the only remaining lever is overlap.

## Why per-split double buffering needs a second arena

A temporary log in `ggml_backend_sched_copy_input` printed the destination of each weight copy.
Consecutive splits reuse the same destination offset:

```text
split 4  on Vulkan0, blk.0.hc_attn_down.weight -> off 3710848 size 3481600
split 5  on Vulkan0, blk.0.hc_attn_up.weight   -> off 3710848 size 3481600
split 16 on Vulkan0, blk.0.attn_gate.weight    -> off 5173120 size 16711680
split 17 on Vulkan0, blk.0.ssm_out.weight      -> off 5173120 size 16711680
```

`ggml-alloc` packs all splits into one pp backend compute buffer and reuses a region once the
split that owned it is done. Overlapping split k+1's upload with split k's compute therefore
overwrites split k's weights while the GPU still reads them, unless the copies get a second
bank. The uploads also have to be submitted early on the transfer queue to overlap at all, and
the blocking submit path is the only one that is correct today, so the two changes belong
together.

## Two-bank weight pipeline (implemented, off by default)

`GGML_PP_TWO_BANKS=1` turns it on. It is the concrete form of double buffering for pp-dev:

- `llama_context` creates a second backend instance on the pp device. Both instances hold no
  weights, they are scheduler targets only.
- The second instance gets a copy of the device buffer type (`llama_pp_dev::clone_buffer_type`).
  `ggml_gallocr_new_n` hands one buffer to all backends that share a buffer type pointer, so
  without the clone the two banks would share one compute buffer.
- Placement alternates by layer parity (`ggml_backend_pp_dev_tensor_layer`, `blk.<n>.` for
  weights and `-<n>` for graph-named ops), so a layer never shares a bank with its neighbours.
- At the first split of a layer the scheduler uploads the *next* layer's host weights into the
  other bank (`ggml_backend_sched_pp_dev_prefetch`), then this layer computes.
- Uploads are tracked per (tensor, backend) in `sched->pp_prefetched`, so a weight shared by
  several splits of the same bank is uploaded once and splits on other banks still copy it.

Measured on the pp-dev preset, 353-token prompt, same binary:

| config | prompt eval | t/s | output |
| --- | --- | --- | --- |
| one bank (default) | 16.3-17.1 s | 20.6-21.7 | text |
| `GGML_PP_TWO_BANKS=1` | 17.5 s | 20.2 | same text |
| `GGML_PP_TWO_BANKS=1 GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` | 17.4 s | 20.3 | same text |

Decode is unchanged at 7.2-7.3 t/s. Compute buffers: 1019 MiB with one bank, 891 + 211 MiB
with two.

### Why it does not help

Both backend instances run on the same `vk_device`, so they submit to the same queue, and
`ggml_backend_synchronize` waits on the device fence: waiting for the other bank drains the
compute that is already queued for this layer. Dropping the wait would not help either, since a
single queue executes the uploads after the queued compute regardless. Real overlap needs the
uploads to run on a queue that the device can execute concurrently with compute, and a fence
that only covers the uploads.

### The trap found on the way

Before the buffer type clone the two banks shared one compute buffer, which produced garbage
output while looking 2-3x faster (45.9 t/s). Any two-bank work needs the separate buffer and a
text comparison against the one-bank run before trusting a timing.

## Environment variables

| Variable | Type | Effect |
|---|---|---|
| `GGML_VK_HOST_STAGE` | value-based | Vulkan-only. On the multi-device copy path, CPU reads cached host-visible source buffers directly instead of staging through the source GPU. `=0` is off. |
| `GGML_PP_NO_NORM` | presence-based | Leaves RMS norm with its input instead of forcing prefill-sized RMS norm to the pp backend. Any non-empty value is on, including `=0`. |
| `GGML_PP_NORESV_FIX` | value-based | By default the pp backend is re-armed after decode probes. Setting leading `1` keeps the old switch-off behavior. |
| `GGML_ALLOC_HIGH_WATER` | presence-based | Keeps the largest reserved slot size across alternating graph widths. Costs memory, can reduce realloc loops. |
| `GGML_SCHED_DEBUG` | integer | Scheduler split/debug logging. |
| `GGML_SCHED_DEBUG_REALLOC` | integer | Logs unexpected same-size reallocations. |
| `GGML_SCHED_COPY_PROFILE` | custom diagnostic | Logs copy size, source/destination buffer types, time, and bandwidth. |
| `GGML_SCHED_COPY_SYNC` | custom diagnostic | Synchronizes copies to measure completed transfer time rather than issue time only. |
| `GGML_SCHED_COPY_MIN_BYTES` | custom diagnostic | Filters out small copies. Default is about 1 KiB. |
| `GGML_VK_PERF_LOGGER` | integer | Vulkan operation timing logger. |
| `GGML_VK_PERF_LOGGER_FREQUENCY` | integer | Logger frequency. |
| `GGML_VK_PERF_LOGGER_CONCURRENT` | presence/value as implemented | Allows logging during concurrent paths. |

## Useful diagnostics

### Scheduler and split behavior

Enable:

```bat
set "GGML_SCHED_DEBUG=1"
```

Look for:

```text
sched_reserve: graph splits = ...
```

High split counts usually mean more input/weight copy traffic.

### Copy profiler

Local diagnostic patch in the repo logs copies:

```bat
set "GGML_SCHED_COPY_PROFILE=1"
set "GGML_SCHED_COPY_SYNC=1"
set "GGML_SCHED_COPY_MIN_BYTES=1024"
```

Look for:

```text
COPY
TOTAL COPY
```

`SYNC=0` measures issue/launch time. For Vulkan async copies this can underreport actual GPU
transfer time. `SYNC=1` serializes and measures completed transfer time.

### Vulkan logger

Enable:

```bat
set "GGML_VK_PERF_LOGGER=1"
```

Look for:

```text
Vulkan Timings:
```

## Important file references

- `common/arg.cpp`
  - `parse_device_list`
  - `parse_tensor_buffer_overrides`
  - `--no-op-offload`

- `common/pp-dev.cpp`
  - `--pp-dev`
  - `--pp-dev-resident`

- `docs/pp-dev.md`
  - pp-dev flags and runtime env vars

- `src/llama-model.cpp`
  - `make_cpu_buft_list`
  - pp-dev resident override installation

- `src/llama-model-loader.cpp`
  - `select_weight_buft`
  - `-ot ".*=CPU"` resolution
  - mmap warning for CPU overrides

- `src/llama-pp-dev.cpp`
  - `PP_BACKEND_MIN_BATCH = 32`
  - `set_offload_backend`
  - `build_resident_overrides`

- `src/llama-context.cpp`
  - pp backend added to scheduler backends
  - `pipeline_parallel` condition
  - `sched_copy_experts`

- `ggml/src/ggml-backend-pp-dev.cpp`
  - `ggml_backend_pp_dev_force_weighted_op`
  - `ggml_backend_pp_dev_force_flash_attn`
  - `ggml_backend_pp_dev_force_rms_norm`

- `ggml/src/ggml-backend.cpp`
  - scheduler assignment
  - copy input path
  - host weight callback
  - custom copy profiler

- `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp`
  - multi-device Vulkan buffer copy
  - `GGML_VK_HOST_STAGE` path

- `ggml/src/ggml-vulkan/ggml-vulkan-pp-dev.cpp`
  - `ggml_vk_pp_dev_host_stage`

## Final practical conclusion

The main avoidable-copy lever is not "double buffering". For this repo and measured setup:

1. Use `--load-mode none` when using `-ot ".*=CPU"` and pp-dev.
2. Put the device you want to read weights in place first in `-dev`, if it is UMA and has a good host
   buffer.
3. Use `GGML_VK_HOST_STAGE=1` for cross-device host-buffer copies.
4. Use `--pp-dev` to move prefill compute to the better compute device.
5. Use `--pp-dev-resident` only when that pp device is actually assigned model layers by `-dev` and
   tensor split.
6. Keep the pp device out of `-dev` if you want it mostly idle during decode/TG.

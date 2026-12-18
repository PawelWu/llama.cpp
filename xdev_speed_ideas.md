# Cross-device speed ideas: what was already tried and try order

Date: 2026-12-17. Tree: `select-encode-device`, uncommitted PoC flags
`GGML_SCHED_EVENT_SYNC=1` + `GGML_VK_XDEV_HOST_WEIGHT=1`.
Model under test: `Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0-noPLE.gguf` + PLE shard,
`-dev Vulkan1 --pp-dev Vulkan0`, 4821-token prompt, n=256.

Current best pair (same build, both flags):
PP 84.39 t/s, TG 6.69 t/s. Baseline: PP 74.96, TG 6.23.

## The six ideas and what the md files say

### 1. Background weight copy into double buffer

Already tried. Do not repeat.

- Branch `pp-dev-two-bank` (`f751240ec`): `GGML_PP_TWO_BANKS=1` gives the prefill
  device a second backend with its own compute buffer, layers by parity, next layer
  uploaded while current computes. Measured 20.2 t/s against 20.6-21.7 t/s for one
  bank, identical output. Reason: both banks submit to the same device queue, and the
  synchronize waits on the device fence, so it drains the current layer.
- Branch `origin/double-buffering-poc` (`16fbb7500`, `double-buffering-investigation.md`):
  ring/chunk streaming from pinned RAM on AMD dGPU. Investigation only.
- `GGML_SCHED_COPY_LOOKAHEAD` (`handoff.md` 8.10): correct output, never faster.
  RTX 4050 reports `single_queue = true`, so copy and compute share one FIFO and
  cannot overlap. `docs/pp-dev-copies.md`: scheduler `n_copies` is off with `--pp-dev`.

### 2. Whole-layer sticky assignment to cut ~1672 splits

Not implemented yet. No sticky knob exists.

Existing fork knobs to A/B first (no code):
`GGML_PP_NO_FA`, `GGML_PP_NO_NORM`, `GGML_PP_MID`, `GGML_PP_DEV_MAX_SPLITS`
(default 100; the PoC bat raises it to 4000), `GGML_PP_NORESV_FIX`.

What the md files say:
- `pp_dev_split_overhead.md` Option A: sticky layer assignment, ~40 lines, target
  1-2 splits per layer instead of ~28, 1730 -> ~120 splits.
- Same file, 27B test: base 73.2 t/s (1649 splits), `NO_FA` 70.3 (1649),
  `NO_NORM` 66.9 (1626), both 64.3 (1626), no pp-dev 126.2 (1 split).
- `perf_trace.md` F5: 1186 splits, 18 per layer, 5 avoidable? The norm rule was
  tested and is a no-op (4.1a, 4.1c); duplicate activation copies follow split count.
  This is the remaining lever for version 2.

### 3. `--pp-dev-resident` / `-ts` share, card VRAM is maxed

Knob exists: `GGML_PP_LAZY_BUFFER` frees the pp compute buffer when a ubatch does not
use it (between prefill bursts), and releases it once after reserve so later models can
use the memory. Companion `GGML_PP_LAZY_KEEP_RESERVE` skips the post-reserve release.
See `docs/pp-dev.md`. `--pp-dev-resident` keeps the weights of layers assigned to the
pp device in its own VRAM; needs the pp device in `-dev` and a `-ts` share.

What the md files say:
- `super_sweep.md` 5: `--pp-dev-resident` at `-ts 90,10` gave PP +3.1 % and freed
  1120 MiB of host RAM; TG noise-limited.
- `perf_trace.md` 4.1d: at 5k, `-ts 80,20 --pp-dev-resident` was +15.7 % PP; on
  prompt_20000 it collapsed to 80.79 t/s (vs 144.27 at 100,0), and 90,10 lost 23 %
  TG. Do not raise residency as a blanket change; test with lazy buffer.
- `docs/ub-vram-4050.md`: 4050 heap ~4661-4709 MiB at ub 2048, budget 4400-4800;
  draft context is 2583.8 MiB of that; no unload/reload path for draft exists today.

### 4. `VK_EXT_external_memory_host` GPU-side import/copy

Path exists in code, already probed, effectively closed.

- `ggml-vulkan-buffers.cpp` has `ggml_vk_create_buffer(..., import_ptr)` and
  `host_allocations[]` per-device views.
- Gate `ggml_vk_host_buffer_import_usable()` excludes AMD (re-faults every page of
  imported host memory per submission). On this rig NVIDIA0 + AMD1 gives
  `host_buffer_import_count = 1`, so `vk_instance.multi_device = false` and the import
  path is off (`ggml-vulkan.cpp` ~6837-6870, `ggml-vulkan-buffers.cpp` ~395).
- `tasks.md` item 3 closed: `bench_import` showed NVIDIA V0 imports OK, but shader
  reads from imported host memory run ~6.4 GB/s vs 13.37 GB/s for a single V0 DMA
  copy; staging into VRAM wins. `handoff.md` 8.2: AMD driver rejects imports with
  `ErrorInvalidExternalHandle`, and Vulkan1 `max_buffer_size` is under 3 GB.

No knob to enable it. Not a candidate unless the driver/rig changes.

### 5. Async/batched weight copy with ring staging

PoC already gives +12.6 % PP / +7.4 % TG (`GGML_SCHED_EVENT_SYNC=1` +
`GGML_VK_XDEV_HOST_WEIGHT=1`). Ring staging not tried.

What the md files say:
- `perf_trace.md` F2: cross-device `cpy_tensor_async` returns false (looks up source
  on destination device), all 1524-1666 copies use the blocking fallback; `async=2`.
- `pp_dev_split_overhead.md` Option B (one copy per split) and Option C (real
  cross-device async copy) are medium-size; `GGML_VK_HOST_STAGE=1` already skips the
  source GPU stage for cached host sources.
- `handoff.md` 8.10 lookahead failed because of single queue; a real cross-device
  async copy is different (two devices, two queues).

### 6. Microbatch pipelining for activation sync

Hardest, not tried.

- Scheduler `n_copies` mechanism exists, but `pipeline_parallel` is false when
  `--pp-dev`, `-ot` overrides or MoE cache are set (`docs/pp-dev-copies.md`,
  `src/llama-context.cpp`; same in `dspark_v0.md` item 5: pipelined speculative loop
  needs async contexts).
- `pp_dev_split_overhead.md` Option D: whole-ubatch submit batching, touches upstream
  scheduler heavily.
- `dspark_v0.md` item 5: pipeline draft/verify across devices, only after simpler
  levers.

## Try order (cheapest to hardest)

| # | idea | cost | state |
|---|---|---|---|
| 1 | 2a: existing knobs A/B (`NO_FA`, `NO_NORM`, `MID`, `MAX_SPLITS`) | env only | DONE - no gain |
| 2 | 3: `--pp-dev-resident` + `-ts` + `GGML_PP_LAZY_BUFFER` | config only | DONE - worse |
| 3 | 2b: sticky whole-layer assignment | ~40 lines scheduler | DONE - worse |
| 4 | 5: async/batched weight copy + ring staging | extend event PoC | DONE - no gain |
| 5 | 6: microbatch activation pipeline | hard, scheduler | NEXT |
| - | 1: double buffer background copy | already tried | CLOSED |
| - | 4: external memory host import | already probed | CLOSED |

## Progress log

### Step 1 - existing knobs A/B (DONE)

Harness: `prompts_perf/poc_sync_coder.bat`, `N=256`, `GGML_SCHED_EVENT_SYNC=1`,
`GGML_VK_XDEV_HOST_WEIGHT=1`, `GGML_VK_HOST_STAGE=1`.
Same-session baseline repeat `coder256_evxw_rep.log` = PP 95.69, TG 6.69, splits 1672.
The older `coder256_evxw.log` (84.39) was from the previous session and is not comparable.

| run | env | splits | PP t/s | TG t/s |
|---|---|---:|---:|---:|
| baseline repeat | - | 1672 | 95.69 | 6.69 |
| nofa | `GGML_PP_NO_FA=1` | 1672 | 94.65 | 6.44 |
| nonorm | `GGML_PP_NO_NORM=1` | 1671 | 90.10 | 6.69 |
| mid | `GGML_PP_MID=1` | 1720 | 92.39 | 6.68 |

Verdict: existing knobs do not cut the 1672 splits and do not help. None is
recommended. This matches `pp_dev_split_overhead.md` and `perf_trace.md` F5.

### Step 2 - resident + `-ts` + lazy buffer (DONE)

Harness: `prompts_perf/poc_sync_coder_ts.bat`, `N=256`, same two PoC flags +
`GGML_VK_HOST_STAGE=1`, `GGML_PP_LAZY_BUFFER=1`.

| run | layout | V0 model buf | splits | PP t/s | TG t/s |
|---|---|---:|---:|---:|---:|
| baseline repeat | `-dev Vulkan1 --pp-dev Vulkan0` | 0 | 1672 | 95.69 | 6.69 |
| lazy only | same + `GGML_PP_LAZY_BUFFER=1` | 0 | 1672 | 83.49 | 6.69 |
| ts 95,5 on | `-dev Vulkan1,Vulkan0 -ts 95,5 --pp-dev-resident` | 1269 MiB (1 layer) | 1648 | 70.42 | 5.35 |
| ts 90,10 on | same at `-ts 90,10` | 2516 MiB (3 layers) | 1582 | 53.98 | 4.83 |

Verdict: lazy buffer frees the pp compute buffer after reserve (465 MiB) and
between prefill bursts (422 MiB), but gives no speed and does not raise the fit
layer count. Resident layers on Vulkan0 hurt both axes: decode now has to run
those layers on Vulkan0, so each token pays the cross-device trip; prefill also
gets slower (Vulkan1 weights leave the host buffer for the device buffer and
the pp compute buffer reallocates). Do not use `--pp-dev-resident` on the Coder
model with this card.

### Step 3 - sticky ops on pp backend (DONE)

Tried two versions, both behind `GGML_PP_STICKY=1` (now removed), gemma base_b,
`GGML_PP_DEV_MAX_SPLITS=4000` so pp-dev stays on.

| run | splits (reserve) | PP t/s | TG t/s | note |
|---|---:|---:|---:|---|
| baseline | 742 | 638.5 | 19.9 | same build, guard raised |
| sticky (stay if src is on pp) | 923 | 593.1 | 20.6 | slower, more splits |
| sticky (all non-weight ops to pp) | 1017 | 648.7 | 20.7 | more splits, no real PP gain |
| sticky + event PoC | 923 | hung | - | did not finish in 120 s |

The second version gave the same split count as the first because the remaining
V1 nodes are preallocated tensors (KV cache, states) and weight-owned ops
(`GET_ROWS`, `MUL_MAT_ID`). Moving non-weight ops to pp only creates more
boundaries with those nodes. A true layer-level sticky placement must also move
the KV/state access to pp (copy the KV cache once per layer), which is a much
larger change. Idea 2 is closed in its simple form.

### Step 4 - async/batched weight copy + ring staging (DONE)

Tried behind `GGML_VK_XDEV_ASYNC=1` (now removed), Coder, N=256, same flags as
baseline (`GGML_SCHED_EVENT_SYNC=1`, `GGML_VK_XDEV_HOST_WEIGHT=1`,
`GGML_VK_HOST_STAGE=1`).

The change queued cross-device host-weight copies into the destination compute
context instead of one blocking write per tensor. A 256 MiB host staging buffer
on Vulkan0 held all copies of one split; offset reset when the compute context
was created. Larger splits fell back to the blocking write.

| run | PP t/s | TG t/s |
|---|---:|---:|
| baseline (first) | 85.05 | 6.50 |
| async copy | 93.99 | 6.62 |
| baseline (repeat) | 94.93 | 6.63 |

The first baseline ran slow (clock/thermal noise); the repeat baseline is the
fair comparison. Async copy is equal or slightly worse (93.99 vs 94.93 PP,
6.62 vs 6.63 TG). Per-tensor fence waits are not the cost. The cost is the
staging memcpy plus DMA bandwidth for every copied weight, which batching does
not reduce. Idea 5 is closed.

### 20k prompt check (preset settings)

Coder, `prompt_20000.txt` (19650 tokens), `-c 85000`, N=256, values from
`d:/sandbox/preset-vetted.ini` [*] + Coder section.

| run | PP t/s | TG t/s |
|---|---:|---:|
| baseline (EV=0, XW=0) | 105.59 | 6.07 |
| event + host weight (EV=1, XW=1) | 107.44 | 6.49 |

PP +1.8 %, TG +6.9 % on ms/token (154.0 vs 164.7 ms). Baseline output stopped at
230 tokens; PoC at 256, so TG compares per-token time.

### 50k prompt check (preset settings)

Coder, `prompt_50000.txt` (49602 tokens), `-c 85000`, N=256, same preset settings.

| run | PP t/s | TG t/s |
|---|---:|---:|
| baseline (EV=0, XW=0) | 111.92 | 6.79 |
| event + host weight (EV=1, XW=1) | 115.56 | 7.30 |

PP +3.3 %, TG +7.5 %. Same direction as 20k, no collapse at long context.

### Step 5 - microbatch activation pipeline (test 1)

Cheap probe first: same Coder prompt (4779 tokens), EV=1, XW=1, smaller ubatch.

| run | ub | PP t/s | TG t/s |
|---|---:|---:|---:|
| baseline (Step 4 repeat) | 2048 | 94.93 | 6.63 |
| micro ubatch | 1024 | 76.00 | 7.85 |
| micro ubatch | 512 | 53.08 | 7.86 |

Smaller ubatches copy the weights once per ubatch, so PP drops. TG differs by clock
noise, not by ubatch.

Pipeline PoC (`GGML_PP_PIPE=1`, forced `n_copies=3` with pp-dev, host weight split
copies kept in one slot): reserve tried to allocate a 63.8 GB Vulkan1 compute
buffer and failed. The scheduler retried without pipeline parallelism.

| run | PP t/s | TG t/s | note |
|---|---:|---:|---|
| baseline | 100.19 | 7.78 | -
| `GGML_PP_PIPE=1` | 101.78 | 7.62 | fell back, no pipeline |

Verdict: n_copies triples the activation/input buffer far past VRAM. The PoC code
is removed. Full idea 6 needs a custom two-slot activation scheme that does not
multiply every split input by three. Step 5 is closed for this hardware.

### Split-on investigation (Coder, 4821-token prompt)

With `-dev Vulkan1,Vulkan0 -ts 95,5 --pp-dev-resident`, weights load into the
Vulkan1 device buffer (26.3 GB), so pp-dev copies stage through Vulkan1 GPU.
Adding `-ot ".*=CPU"` moves non-resident weights to cached `Vulkan1_Host` and
uses the direct host copy path.

| run | order / ts | OT | PP t/s | TG t/s | note |
|---|---|---|---:|---:|---|
| ts95 current | Vulkan1,Vulkan0 / 95,5 | - | 77.62 | 5.10 | N=256 |
| ts95 host | Vulkan1,Vulkan0 / 95,5 | `.*=CPU` | 89.33 | 6.66 | N=64 |
| ts95 host no FA | same + `GGML_PP_NO_FA=1` | `.*=CPU` | 89.98 | 6.70 | no gain |
| ts90 host | Vulkan1,Vulkan0 / 90,10 | `.*=CPU` | 96.06 | 5.69 | 3 resident layers |
| ts90 host no FA | same + `GGML_PP_NO_FA=1` | `.*=CPU` | 95.47 | 5.61 | no gain |
| ts85 host | Vulkan1,Vulkan0 / 85,15 | `.*=CPU` | 14.26 | 4.92 | V0 VRAM pressure |
| swapped order | Vulkan0,Vulkan1 / 5,95 | `.*=CPU` | 101.50 | 4.97 | output layer on V1 |

Profile (`GGML_SCHED_SPLIT_PROFILE=1`, `GGML_VK_PP_DEV_PROFILE=1`) on ts95 host:
ubatch splits = 1649, total loop 18.4 s, copy = 18.0 s, submit = 0.2 s.
Inside copy: event waits = 11.1 s, actual copy = 6.9 s. Attention/KV copies are
small and staged at 1.5-5 GB/s; leaving FA on the KV owner (`GGML_PP_NO_FA=1`)
changes nothing. The main wait is the per-split destination event before the
single-buffered host weight copy overwrites its buffer. Next lever: two weight
copy slots on the transfer queue so split i+1 copy overlaps split i compute.

### Output verification and EV+XW race fix (Coder, 5005-token story prompt)

Prompt: `prompts_perf/prompt_story5k.txt`. A story has character facts in the
middle (Norman: red leather coat, Marlboros), then asks for a summary and what
each character wears and smokes. Output was checked by text, not timings.

| run | EV | XW | PP t/s | TG t/s | output |
|---|---:|---:|---:|---:|---|
| baseline | 0 | 0 | 89.2 | 7.82 | correct |
| EV only | 1 | 0 | 94.6 | 7.84 | correct |
| XW only | 0 | 1 | 94.4 | 7.86 | correct |
| EV+XW old build | 1 | 1 | 107.3 | 8.55 | 250 `!` tokens, trash |
| EV+XW fixed | 1 | 1 | 91.4-93.5 | 7.55-7.79 | correct, Norman facts right |

Cause: `GGML_VK_XDEV_HOST_WEIGHT` writes with `ggml_vk_buffer_write` on the
transfer queue. With `GGML_SCHED_EVENT_SYNC=1`, the scheduler only queues a GPU
wait on the dst compute queue (`event_wait`), so the CPU-side transfer write can
overwrite the pp-dev weight buffer while the previous split still computes on
it. With EV off, the scheduler calls `ggml_backend_synchronize` before the copy,
so the race does not happen. EV only and XW only are both correct.

Fix: `ggml_vk_synchronize(ctx)` before the host weight write in
`ggml_backend_vk_cpy_tensor_async`. EV+XW now produces correct text but is not
faster than EV only or XW only. The earlier EV+XW 20k/50k PP/TG gains used
trash output and are invalid.

Template check: server with `--chat-template-file chat_template.jinja`,
`--chat-template-kwargs {"preserve_thinking":true, "reasoning_effort":"medium"}`
and `--reasoning on` works after the knob fix and gives correct reasoning. With
`max_tokens=1200` all tokens went to thinking, so `content` was empty; use a
larger token budget or `reasoning_effort: low`. The template itself did not
cause the trash output.

### 50k A/B: EV+XW and MTP on/off (Coder-MTP, prompt_50000.txt)

Model: `Coder_MTP/...-00001-of-00002.gguf` (MTP head in the gguf), 49604 prompt
tokens, `-c 85000 -b 2048 -ub 2048`, temp 0.8, seed 42, N=256, `--ignore-eos`
(the repeated prompt ends in about 29 tokens without it). MTP flags:
`--spec-type draft-mtp --spec-draft-device <pp-dev GPU> --spec-draft-n-max 3
--spec-draft-adaptive --spec-draft-n-batch 1024 --spec-draft-type-k q5_1
--spec-draft-type-v q5_1`. Host stage on for all runs.

Current Vulkan order on this machine was AMD=Vulkan0, NVIDIA=Vulkan1 (swapped
from earlier logs); the test bat auto-detects it. Weights stay on AMD,
pp-dev/draft on NVIDIA.

| run | EV | XW | MTP | PP t/s | TG t/s | draft acceptance |
|---|---:|---:|---:|---:|---:|---|
| base | 0 | 0 | off | 128.50 | 7.80 | - |
| EV+XW | 1 | 1 | off | 133.95 | 7.71 | - |
| MTP | 0 | 0 | on | 110.51 | 7.60 | 0.523 (135/258), mean len 2.12 |
| EV+XW+MTP | 1 | 1 | on | 111.05 | 6.40 | 0.523 (135/258), mean len 2.12 |

MTP on adds about 1624 graph nodes (8469 vs 6845) and 11 splits to the pp graph,
so PP drops about 15 %. Acceptance per position is (0.642, 0.375, 0.108), so the
third draft token rarely survives. With adaptive max 3, MTP did not help TG in
this test. Suggest max 2 with adaptive if retested.

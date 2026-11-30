# pp-dev split overhead: analysis and options

Context: the intermittent prefill stall on the fork's `llama-server`, where a prefill
ubatch takes 10 s to 690 s and sometimes ends in `vk::Queue::submit: ErrorDeviceLost`
on Vulkan0 (RTX 4050, also the desktop GPU).

## Mechanism

Per prefill ubatch the scheduler runs `ggml_backend_sched_compute_splits()`
(`ggml/src/ggml-backend.cpp:2275`). For every split it:

1. syncs the previous backend (event wait or full `ggml_backend_synchronize`)
2. copies each input tensor (`:2294-2308`)
3. submits the split graph async (`:2311`)

Step 2 is the expensive one. `ggml_backend_tensor_copy_async()` (`:909`) uses
`cpy_tensor_async` only when the Vulkan backend can do it, and
`ggml_backend_vk_cpy_tensor_async()` (`ggml-vulkan.cpp:14751`) returns false for
cross-device copies. The fallback is:

```cpp
// ggml-backend.cpp:925
ggml_backend_synchronize(backend_src);
ggml_backend_synchronize(backend_dst);
ggml_backend_tensor_copy(src, dst);   // blocking, own submit + fence wait
```

`ggml_backend_vk_synchronize()` is a full queue drain plus `ggml_vk_graph_cleanup()`.
So each cross-device input copy costs two device drains and one blocking submit.

pp-dev forces only weighted ops, rms_norm and flash attention onto the pp backend
(`ggml/src/ggml-backend-pp-dev.cpp`). Everything else follows its inputs, so the
graph ping-pongs Vulkan1 -> Vulkan0 -> Vulkan1 once per residual/add:

```
sched_reserve: graph (pp bs=2048, tg bs=1): nodes = 7158, splits = 1730
```

7158 nodes / 1730 splits = a split every 4 nodes, i.e. roughly 1700 drains plus
2000+ blocking copies per ubatch.

## Cost model

| ubatch tokens | splits | time | ms/split |
|---|---|---|---|
| 42 | 1697 | 9430 ms | 5.56 |
| 48 | 1697 | 9330 ms | 5.50 |
| 90 | 1697 | 11022 ms | 6.49 |
| 640 | 1721 | 12401 ms | 7.21 |
| 2048 | 1737 | 17560 ms | 10.1 |

48 tokens of prefill cannot take 9.3 s of compute. The cost is per split, not per
token, and it is about 5.5 ms of round trip. At 400 ms per round trip you get the
692 s stall. When one submit never completes, the driver declares the device lost,
and because the 4050 also renders the desktop the recovery freezes the OS.

Not the cause (already ruled out): copy bandwidth (4-11 GB/s measured), VRAM
capacity (11.2 GB/s at 91 percent usage), draft catch-up, PLE direct-io reads.

## Options

### A. Sticky layer assignment (best ratio, about 40 lines)

Make ops stay on the pp backend once their inputs are there, instead of forcing
only weighted ops. Target: 1-2 splits per layer instead of about 28, i.e.
1730 -> about 120. Also cuts copy volume, because activations stop bouncing.
Risk: the KV cache lives on Vulkan1, so flash attention and its cache copy need
care.

### B. One copy per split instead of one per tensor (medium)

Collect all inputs of a split into one staging upload and one submit+fence,
instead of N blocking copies each with its own fence.

### C. Stop draining both devices per copy (medium)

Give Vulkan a real cross-device `cpy_tensor_async` using the existing
`sync_staging` buffer (`ggml-vulkan-buffers.cpp:400`), so the fallback at
`ggml-backend.cpp:925` never fires. Also replace the `ggml_backend_synchronize`
at `:2288` with the event path that already exists.

### D. Whole-ubatch submit batching (biggest win, biggest change)

Keep command buffers open across splits on the same backend and wait once at the
end. Touches upstream code heavily.

### E. Fail-fast guard (defensive, small)

If `n_splits` on the pp backend exceeds a threshold, log a loud warning and/or run
that graph on the model device. Cheap insurance for the desktop GPU.

### F. Measure whether pp-dev is a win at all (no code)

A/B prefill throughput with and without `--pp-dev` on the same prompt. Observed
prefill for the same prompt and build: 116 t/s (pid 51672), 28 t/s (tg1), 65 t/s
(tg2). If prefill without pp-dev is not much slower, dropping pp-dev removes the
freeze risk for free.

## Measurement plan

Step 1: attribute the 5.5 ms per split. `GGML_SCHED_SPLIT_PROFILE=1` prints one
line per graph:

```
ubatch splits = N | loop sync = ms, copy = ms, submit = ms, other = ms |
drains = N (ms), event waits = N (ms), blocking copies = N (ms)
```

Which bucket dominates decides the fix: sync -> C, copy -> B, submit -> A.

Step 2: A/B the split count with the existing knobs, same prompt, read the
`splits =` value and prompt eval t/s:

| run | env | expectation |
|---|---|---|
| baseline | - | 1730 |
| no flash attention | `GGML_PP_NO_FA=1` | fewer |
| no rms norm | `GGML_PP_NO_NORM=1` | fewer |
| both | `GGML_PP_NO_FA=1 GGML_PP_NO_NORM=1` | fewest |
| experts on pp | `GGML_PP_MID=1` | more |
| no pp-dev | - | 1 split, prefill on Vulkan1 |

## Test results (2026-11-28)

Ran Step 1 (per-split attribution) and Step 2 (knob A/B) on `prompt_2100.txt` (2419 tokens, ubatch 2048).

Correction: the multi-split path **did** reproduce in these runs. The first `ubatch splits` line is the
probe graph (1 split); the real prefill ubatch that follows had 1649 splits, most of them on Vulkan0.
The table above was originally read from the first profile line only.

| run | env | sched_reserve `splits =` | prefill t/s | prefill ubatch splits | where |
|---|---|---|---|---|---|
| base | `--pp-dev Vulkan0` | 1675 / 1 | 73.2 | 1649 | mostly Vulkan0 |
| nofa | `GGML_PP_NO_FA=1` | 1675 / 1 | 70.3 | 1649 | mostly Vulkan0 |
| nonorm | `GGML_PP_NO_NORM=1` | 1626 / 1 | 66.9 | 1626 | mostly Vulkan0 |
| nofanonorm | both | 1626 / 1 | 64.3 | 1626 | mostly Vulkan0 |
| nopp | (no pp-dev) | 1 / 1 | **126.2** | 1 | Vulkan1 |

Per-ubatch profile (real prefill ubatch, not the probe):
```
ubatch splits = 1649 | loop sync = 19.6 ms, copy = 4786.6 ms, submit = 194.7 ms
drains = 5851 (2990.7 ms), event waits = 0, blocking copies = 0
```

**Interpretation:**
- `splits = 1675 / 1` in `sched_reserve` means 1675 total splits planned, but only 1 on the pp-dev
  backend (Vulkan0) at reserve time. This is **not** what compute does.
- At compute time the same graph splits ~1650 times, and most splits land on Vulkan0 (pp-dev).
- pp-dev copies weights to Vulkan0 and runs the ops there, but every op is separated by cross-device
  copies and device drains, so prefill is ~2x slower than no pp-dev.
- Without pp-dev: **126 t/s** prefill. With pp-dev: **64-73 t/s**.

**Why the stall runs were worse:**
The stall runs (llama_stall.log: 40k tokens, 692 s; llama_error.log: 12k tokens, 100-255 s stalls)
had a draft model on Vulkan0, which roughly doubled the split count (1688 vs 1649) and added the
draft device to every drain. The guard is needed for both cases; the draft case just hits the limit
sooner.

**Immediate conclusion (Option F):** pp-dev is a net loss for this model/hardware. It splits prefill
into ~1650 tiny cross-device pieces per ubatch, which is the freeze. Dropping pp-dev is faster even
before considering the freeze risk.

## Follow-up (2026-11-30): multi-split reproduced, guard implemented

### Reproducer

Any prefill ubatch of 2048 tokens with `--pp-dev` reproduces the multi-split path (see the
2026-11-28 table above). The worst case adds a draft model on the pp device and forces the main
weights off the GPU:

```
--pp-dev Vulkan0
--model-draft ... --device-draft Vulkan0 --override-tensor-draft .*=Vulkan0
-ot .*=CPU
--batch-size 2048 --ubatch-size 2048
```

with `prompt_40000.txt` (38066 tokens). `prompts_perf/pp_fallback_test.bat` runs this.

### What the counters show

- `sched_reserve` reports `splits = 1691 / 1`, i.e. only 1 split on pp-dev at reserve time.
- At compute time the same graph splits `1664-1688` times, of which `1350-1362` land on
  Vulkan0 (pp-dev). Reserve is not predictive, so the guard must run at compute time.
- Per-ubatch profile before any fallback:

```
ubatch splits = 1688 | loop sync = 61.6 ms, copy = 16471.6 ms, submit = 124.2 ms
drains = 10213 (11592.6 ms), event waits = 0, blocking copies = 0
```

That is about 28 s per 2048-token ubatch, which is the freeze.

### Why the first "clear n_splits" attempt was wrong

`llama_context::graph_compute` calls `ggml_backend_sched_graph_compute_async` once and does not
retry. Clearing `sched->n_splits` and returning success therefore **skips the ubatch**: the KV
cache is never written, and the run reports a fake `2733 t/s`. Any such number must be discarded.

Re-splitting the same graph is also unsafe. `ggml_backend_sched_split_graph` rewires the original
nodes (`node->src[j] = tensor_id_copy(...)`, ggml-backend.cpp:1902) to copies owned by
`sched->ctx`, and the Vulkan graph optimizer reorders `graph->nodes` in place. A second split frees
`sched->ctx`, so those `src` pointers dangle; observed as
`GET_ROWS src1 type F32` (should be I32). `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` hides the crash, which
confirms the mutation. A correct re-split would need to snapshot and restore every node `src` and
the node order, which is too invasive for a safety guard.

### Implemented guard (Option E, safe variant)

In `ggml_backend_sched_alloc_graph`, after `ggml_backend_sched_split_graph`:

- count splits whose `backend_id == sched->offload_backend_id`
  (pp-dev is a normal Vulkan backend, so it is identified by the id set through
  `set_offload_backend`, not by a backend name);
- if the count exceeds `GGML_PP_DEV_MAX_SPLITS` (default 100), log a warning and set
  `sched->pp_dev_disabled`;
- on every later `alloc_graph`, force `offload_backend_id = -1` before splitting
  (`set_offload_backend` re-arms it per ubatch, hence the sticky flag).

The current graph still computes correctly; pp-dev is dropped from the next ubatch on. A full
re-split is deliberately avoided because of the `src` rewiring above.

### Results

2419-token A/B (draft on Vulkan0, `-ot .*=CPU`), identical args, temp 0:

| run | guard | prefill | generated | draft acceptance |
|---|---|---|---|---|
| A | pp-dev, guard | 78.8 t/s | `provided` | 3/8, mean 2.50 |
| B | no pp-dev | 92.3 t/s | `provided` | 3/8, mean 2.50 |

A is slower only by the one pp-dev ubatch that runs before the guard fires. Identical output and
identical acceptance stats confirm the prefill KV is correct.

40k-token reproducer: guard fires once, the first ubatch still does 1664 splits (~9 s), all
following ubatches run with 1 split. No crash and no multi-minute freeze. The remaining wall time
in that repro is CPU-bound because it forces `-ot .*=CPU`; it is not the split stall.

## Updated recommended order

1. **Fail-fast guard (Option E)** - implemented as the sticky `pp_dev_disabled` flag above. It
   bounds the pp-dev cost to a single ubatch instead of every ubatch.
2. **Make pp-dev opt-in with a desktop-GPU warning** - document that `--pp-dev` on the display GPU
   risks an OS freeze when a draft model shares that device.
3. **Do not invest in A/B/C/D** until the multi-split trigger is understood. The test shows pp-dev
   is harmful here, not just slow.
4. If the multi-split path must be supported, then A (sticky assignment) is the fix, but only after
   confirming it helps the draft-on-pp-dev case.

# MTP + h_nextn findings (handover)

Status: the TQ3 MTP draft now passes `check_tensor_dims` after the `hc_head_*` fallback port,
and the `ggml/src/ggml-backend.cpp:346: GGML_ASSERT(buffer) failed` crash is fixed - the MTP graph was
building k-pool inputs for a dense nextn layer.

## Crash isolation (verified this session)

| config | exit | dev rows | splits | last log line |
|--|------|----------|--------|---------------|
| pp-dev Vulkan0, no MTP (ple_ppdev_test.bat 2048) | 0 | n/a | ok | PP 90.35 t/s |
| pp-dev Vulkan0 + MTP, draft Vulkan0 | 0 | no | 2 | MTP drafts accepted |
| pp-dev Vulkan0 + MTP, draft Vulkan1 | 0 | yes | 1 | MTP drafts accepted |
| no pp-dev + MTP, draft Vulkan0 (`... none`) | 0 | no | 2 | MTP drafts accepted |

Conclusion: pp-dev was not causal, `--spec-type draft-mtp` on this qwen4exp trunk was.
All MTP rows above are post-fix, verified this session on the clean build (no `bufchk` prints).

## Assert mechanics

- Line 346 is `GGML_ASSERT(buffer)` inside `ggml_backend_buffer_get_type`. A caller passed a
  NULL buffer. `ggml_backend_buffer_is_host(NULL)` lands here too (via line 325), not at the
  caller's own `GGML_ASSERT`.
- `ggml_backend_tensor_set` / `_get` / `_set_2d` assert their own line
  (`tensor buffer not set`, 535/550/565), so they are not the caller.
- The assert prints right after the draft `sched_reserve` (`nodes = 133, splits = 1/2,
  input objects = 6, input tensors = 7`), with no `realloc cost` line for the draft.
  The `Loading model...` progress line of `llama-cli` interleaves ahead of it.

## Ruled out as the NULL-buffer caller

- `src/llama-moe-cache.cpp:313` `llama_moe_cache_is_host_weight` guards `t->buffer`.
- `src/llama-context.cpp:1547` / `:1748` (`supports_embd_row`, `supports_state_row`) both
  check `src == nullptr` first, and `h_nextn_dev->buffer` is allocated (`ggml_backend_alloc_ctx_tensors_from_buft`
  succeeded, the size line prints before the assert).
- `src/llama-adapter.cpp:343` - no adapter in these runs.
- `src/llama-context.cpp:3561/3581/3694/3713` - state save/load io only, not reached.

## Root cause and fix

- Culprit: `src/llama-kv-cache.cpp:1634` `set_input_k_idxs` on `attn_inp_k_idxs`, reached from
  `llama_model_qwen4exp::llm_graph_input_kpool::set_input` (line 781).
- The MTP graph called `build_inp_kpool` on `mctx_hyb->get_idx() && indexer_kpool > 0` alone, so it built the
  k-pool host inputs for the nextn layer, whose `dsv4_compress_ratios` entry is `0` in the draft GGUF (the array
  carries the trunk ratios, `compress_ratios[48] = 0`).
- With `qsa = false` in `build_layer_attn`, no op consumed `k_idxs` or the `new_pool_*` inputs, ggml left them
  unallocated (`buffer == NULL`), and `set_input` wrote into them anyway.
- Fix: gate `build_inp_kpool` in the MTP graph on `hparams.dsv4_compress_ratios[il] > 0`, the same test
  `build_layer_attn` uses for `qsa`. The trunk keeps building k-pool inputs because its QSA layers consume them.

## Was suspect (unguarded `is_host(x->buffer)`, any NULL lands on 346)

- `src/llama-graph.cpp` 257, 348, 372, 403, 443, 489, 534, 661, 670, 949, 1215, 1255, 1301, 1358, 1437
- `src/llama-kv-cache.cpp` 1634 (the culprit), 1650, 1680, 1923, 1945, 1999
- `src/llama-memory-hybrid-idx.cpp` 745, 746, 747, 748, 769, 772, 775, 824 (`set_input_kpool`, same unallocated inputs)
- `ggml/src/ggml-backend-meta.cpp:895` (`ggml_backend_buffer_get_type(tensor->buffer)`)

No stack trace available: `cdb.exe` is absent, no Windows Debuggers package found. The tensor names came from a
scripted pass that printed `->name` ahead of each suspect site; the pass is not in the tree.

## Side effect worth noting

`common/speculative.cpp:2008`: `llama_set_embeddings_nextn_dev(ctx_tgt, true)` succeeds
(allocates the 80.04 MiB `Vulkan1` h_nextn buffer), then `llama_set_ctx_state_src(ctx_dft, ctx_tgt)`
returns false for a `Vulkan0` draft, so `dev_rows = false` and lines 2010/2011 tear it back down.
The buffer is live even on the `dev rows: no` runs.

## Source-of-truth check

`D:/shared/project/llama.cpp_agentionai` (branch `release/gyro-l`, HEAD `060e10051`):

- Carries the identical `hc_head_*` fallback in `src/models/qwen4exp.cpp` (same validation
  strings), so the ported half matches it rather than diverging.
- Has no `h_nextn_dev`, `supports_state_row`, or `embeddings_nextn_dev` at all. MTP state rows
  come from host there. The assert is in fork-only code; there is nothing there to copy.
- `preset-vetted.ini` TQ3 section keeps `md`, `spec-draft-device`, `pp-dev` commented out at
  `ub = 1024`, `fitt = 400MB`. MTP + pp-dev on TQ3 was never live in that repo.

## Unverified

- The `Qwen3.8-Flash-Next-MTP-ROCmFP4-FAST.gguf` draft declares `expert_count = 512` against
  the TQ3 trunk's `expert_count = 256`. Not yet checked whether that matters functionally.
  Alternative draft with real `nextn.hc_head_*` tensors: `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`.

## Repo state

- `75c151fa8` "llama: add PLE direct-io backend (--ple-backend direct-io)" - committed, nothing pushed.
- The `hc_head_*` fallback edits in `src/models/qwen4exp.cpp` sit on top of it, uncommitted.

## Test drivers

- `prompts_perf/ple_mtp_test.bat [UB] [DRAFT_DEV] [DRAFT] [PPDEV]`
  - `PPDEV=none` drops `--pp-dev Vulkan0`; log `prompts_perf/ple_mtp_test.log`
- `prompts_perf/ple_ppdev_test.bat [UB]` - same TQ3 line without the draft; log `prompts_perf/ple_ppdev_test.log`
- Both kill `llama-server.exe` / `llama-cli.exe` once at the top. Run them in the foreground
  (a second 27+ GiB load OOMs the machine if the first instance survives).

## Next moves

1. Done: the assert is root-caoked (see above). It was not weight-shape specific - the nextn layer is dense.
2. Confirm pp-dev Vulkan0 + MTP at `b=ub=2048` across Vulkan1 (Radeon 760M) + Vulkan0 (RTX 4050),
   and report TQ3 params against `D:/sandbox/preset-hybrid.ini`.
3. Try `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` as the draft (real `nextn.hc_head_*` weights) for the same configs.

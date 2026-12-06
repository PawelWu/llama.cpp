# MTP Port Tasks: Transplant agentionai Features

Source: `D:\shared\project\llama.cpp_agentionai\common\speculative.cpp` (struct `common_speculative_impl_draft_mtp`)

Target: `D:\sandbox\llama.cpp-refactored\common\speculative.cpp` (struct `common_speculative_impl_draft_mtp`, ~line 1882)

---

## Task 1: Cost Control (`common_speculative_cost_ctl`)

**Location**: `draft()` method (~line 2204 in fork, ~2178 in agentionai)

**What to port**:
- Add `common_speculative_cost_ctl cost;` member to `common_speculative_impl_draft_mtp`
- Initialize `cost.on = params.n_min > 0` in constructor
- In `draft()`:
  - Track per-sequence `cost_lo`/`cost_hi` bounds
  - Call `cost.draft_begin(seq_id)` before drafting loop
  - After each sampled token, call `cost.decide(seq_id, draft_len, p, cost_lo, cost_hi)` → returns `{continue, cost_next}`
  - If `!continue`, stop drafting for that sequence
  - Call `cost.observe_step_ms(step_ms)` after each `llama_process` call
  - Call `cost.draft_end(seq_id, final_len)` after drafting finishes
- Add `print_ctl_stats()` override to print cost stats at end

**Reference**: agentionai lines 2178–2369 (search for `cost.`)

**Impact**: Early-stops short drafts when acceptance is low, saves target verification work. Enables `--spec-draft-n-min` to function.

---

## Task 2: Chunked Prompt Catch-Up

**Location**: `process()` method (~line 2057 in fork, ~2030 in agentionai)

**What to port**:
- The catch-up decode (lines 2089–2161 in fork) currently does ONE `llama_process` call per MTP head with the entire `batch_in` (all prompt tokens)
- agentionai splits this into chunks of size `n_batch_cap` / `n_ubatch`
- Add loop: `for (int batch_beg = 0; batch_beg < n_tokens; batch_beg += n_batch_cap)`
  - Build sub-batch of `min(n_batch_cap, n_tokens - batch_beg)` tokens
  - Run `llama_process` per head on sub-batch
- Use `params.n_ubatch` (or `n_batch_cap` from target context) as chunk size

**Reference**: agentionai `process()` has explicit chunking loop; fork has single pass

**Impact**: Avoids giant graph realloc on long prompts; keeps verify batch sizes stable; reduces "slow step" prefill spikes.

---

## Task 3: Sampler Retune (`spec_retune`)

**Location**: `draft()` method, before sampling loop

**What to port**:
- Add `std::vector<common_params_sampling> smpls_cfg;` member
- Before per-sequence drafting loop, call:
  ```cpp
  if (dp.result_q) {  // rejection sampling path
      spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
  }
  ```
- `spec_retune` rebuilds the draft sampler at the **target's temperature** (rejection sampling requires draft and target to sample from same distribution)
- Only retunes when `dp.result_q` is set (i.e., when caller wants rejection sampling / probabilistic drafting)

**Reference**: agentionai line 2229 + `spec_retune` function at line 36

**Impact**: Corrects draft distribution for rejection sampling; improves acceptance rate when `--spec-draft-sampling probabilistic` or synthetic acceptance is used.

---

## Implementation Notes

- All changes are inside `common_speculative_impl_draft_mtp` – no upstream API changes needed
- Fork already uses `llama_process` + `common_batch` (new API), same as agentionai
- `common_speculative_cost_ctl` struct exists in fork (check `speculative.cpp` ~line 300)
- `spec_retune` function exists in fork (line 36)
- Tag all fork intrusions with `// fork(spec-mtp-port) begin/end`

---

## Test Plan

After each task, run:
```bat
mtp_ab.bat orig256_s42    # device weights, seed=42, n=256
agent_ab.bat t08_256_s42  # agentionai baseline
```
Compare TG (eval time t/s), acceptance rate, mean draft length.

Target: Close the 5.77 → 6.96 t/s gap at equal config.
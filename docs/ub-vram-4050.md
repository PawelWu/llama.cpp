# RTX 4050 VRAM and prefill speed vs ubatch size

Measurements taken on the T3 model with pp-dev enabled.

Model: `Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0-noPLE.gguf` (116.51 B params, 54.36 GiB, TQ3_0)
Draft: `Qwen3.8-Flash-Next-MTP-ROCmFP4-FAST.gguf` (3.88 B, 2.27 GiB), MTP, on Vulkan0
Devices: Vulkan1 = AMD Radeon 760M iGPU (main model), Vulkan0 = RTX 4050 Laptop (6 GiB, pp-dev prefill + draft)
Config: ctx-size 85000, ctk/ctv q5_1, fa on, spec-draft-n-max 7, fitt 250MB
Prompt: `prompts_perf/req_java30k.json`, 143649 chars, 30971 tokens, n_predict 512

## Where the 4050 memory goes (ub=2048, after a 31k prefill)

| Item | MiB |
|---|---|
| MTP draft weights | 2320.8 |
| Draft KV (K 62.4 + indexer 15.6) | 78.0 |
| Draft compute (tg bs=512) | 184.9 |
| pp-dev prefill compute (pp bs=2048) | 947.9 |
| pp-dev staging and copy buffers | up to ~1100 |
| Total heap usage | 4661 - 4709 (79-80% of 5920) |

Heap 0 total is 5920 MiB, but the effective limit is the WDDM/VK memory budget, which
moved between 4400 and 4800 MiB depending on desktop load. Over that point the driver
spills to system memory over PCIe.

The main model never resides on the 4050. It sits on the iGPU (28194.7 MiB weights,
749.3 + 187.3 MiB KV, 900.6 MiB recurrent state, 643.7 MiB compute). pp-dev streams
its weights to the 4050 per prefill ubatch (34-44 xdev copies, ~540 MiB, 7.6-11.8 GB/s).

## ubatch scaling

| ubatch | Vulkan0 pp compute | Heap at 31k prefill | Result |
|---|---|---|---|
| 2048 | 947.95 MiB | 4661 - 4709 MiB | fits, near budget |
| 3072 | 1600.39 MiB | 5455 MiB (92%) | over budget, spills |
| 4096 | 2539.07 MiB | 5639.7 MiB (95%) | over budget, spills hard |

Sync staging scales with the ubatch too: 96 MiB at 2048, 192 MiB at 4096.

3072 and 4096 also raise Vulkan1 compute (643.7 -> 1283.8 MiB at 4096) and CPU compute
(145.0 -> 288.7 MiB at 4096).

## Prefill speed, same prompt, same build

| ubatch | prompt eval | tokens/s |
|---|---|---|
| 2048 | 647163 ms / 30971 tokens | 47.9 |
| 3072 | 265103 ms / 30971 tokens | 116.8 |

3072 is 2.4x faster despite being over the budget. The 2048 run spent most of its time
in `process_ubatch: slow ubatch: 2048 tokens ... submit = 47631 ms`, i.e. the per-ubatch
fixed cost of the pp-dev weight copy dominates when the ubatch is small. Larger ubatches
amortize the xdev copies, which is exactly what pp-dev is built around.

Both runs produced an empty answer: the model emits EOS (248046) as the first generated
token after a full 31k context. This is the known model failure at ~5k+ context and is
unrelated to ubatch size or VRAM.

## Conclusions

1. ub=2048 is the largest size that stays inside the VRAM budget on the 4050. It leaves
   roughly 200-300 MiB of margin at 31k prefill, and less on longer prompts.
2. ub=4096 does not fit. The pp compute buffer alone grows to 2539 MiB and the heap goes
   to 95% with PCIe spill warnings.
3. ub=3072 does not fit either, but it is still the fastest option measured: 116.8 vs
   47.9 tokens/s. The spill costs less than the extra xdev copies saved.
4. The only large decode-only block on the 4050 is the draft context (2583.8 MiB). Dropping
   it during prefill would leave ~1483 MiB used at ub=2048 and ~3056 MiB at ub=4096, which
   would put 4096 back inside the budget. No such unload/reload path exists today; the draft
   is created once at model load. Reloading 2.27 GiB costs about 0.25 s at the copy speeds
   seen in the log.
5. Measuring the 4050 needs the VK heap counters, not just nvidia-smi. `nvidia-smi
   --query-compute-apps` reports N/A on this WDDM driver, and the heap size (5920) is not
   the budget (~4400-4800).

## Reproduce

```
# preset: batch-size / ubatch-size = 2048 or 3072
curl -s -H "Content-Type: application/json" -d @repro/req_java30k_3072.json \
     http://127.0.0.1:11434/completion
```

Watch `copy dst heap 0 used`, `over budget`, `slow ubatch` and `prompt eval time` in
`inside/llama.log` at lv5.

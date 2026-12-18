<!-- fork(pp-dev) begin: fork README, maintained here -->
# This Fork (pp-host-buft)

llama.cpp fork that splits prompt processing and decode across two GPUs: `--pp-dev <device>`
sends the prefill weight ops to a second card (usually the dGPU) while decode stays zero-copy
on the card that owns the model (usually the iGPU).

It works great for dense models which don't fit into dGPU like Qwen 27B. While iGPU has the RAM capacity, dGPU can provide boost to PP.
In my case the numbers went from 35 -> 110 t/s during PP, and TG took minor hit 5.0 -> 4.8 t/s.
Bonus points are that PP performance barely degrades in context 50k+

First the numbers:

| Backend | MTP | Info | PP (t/s) | TG (t/s) |
| --- | --- | --- | --- | --- |
| -dev Vulkan1 --pp-dev Vulkan0 -ot ".*=CPU" | dGPU (V0) | this fork | 110 | 4.8 |
| -dev Vulkan1,Vulkan0 -ts 90,10 --pp-dev Vulkan0 -ot ".*=CPU" -pp-dev-resident on  | dGPU (V0) | this fork | 100 | 4.5 |
| -dev CUDA0 | iGPU (V1) | dGPU + CPU |  120 | 2.5 |
| -dev Vulkan1 | dGPU (C0) | iGPU only | 35 | 4.3 |
| -dev CUDA0,Vulkan1 -ts 10,90 | iGPU (V1) | stock, best split | 70 | 5.0 |

Measured on an Acer laptop: Ryzen 5 8645HS (Radeon 760M iGPU = Vulkan1, 32 GB UMA) +
RTX 4050 6 GB (Vulkan0 / CUDA0), 64 GB DDR5, Qwen3.8-27B-UD-Q4_K_XL, 50k-token Java codegen
prompt at ctx 85k (b/ub 1024, fa on, q4_1 KV, `--load-mode none`).

## How it works
It is built on a per-device host buffer type for integrated GPUs (UMA): weights in
`Vulkan1_Host` are plain system RAM that the iGPU reads in place, which gives the best decode
speed (no VRAM streaming) and the same memory feeds the prefill copies to the PP device.
Enable with `--pp-dev Vulkan0` + `-ot ".*=CPU"`, and put an MTP draft on the dGPU for another
+40-60% TG.
`-pp-dev-resident [on|off]` - turn on when using --pp-dev Vulkan0 with split -dev Vulkan1,Vulkan0 to use Vulkan1 VRAM.
The residency doesn't work great on my machine at 50k+ context - the PCIE gets saturated and performance degrades.

Right now I couldn't make CUDA work as the pp device - it can't access Vulkan_Host memory, so i tried streaming weights from RAM,
in the end it didn't help (got 74 vs 132 t/s).

### What's missing
CUDA as of now can't access host RAM directly, at least with Windows drivers. That leaves some performance on the table and forces the use of Vulkan on Nvidia cards.
It can't be used as --pp-dev, or at least on my machine the performance drops 110 -> 70t/s.

### Additional info
Based on my other forked branch `any-draft-device-fix`, which fixes `--spec-draft-device` when selecting a device
not present in `--device` (it produced "cannot run the operation (NONE)" error).

### Trellis quantization types (ported from `agentionai/hybrid`)
Four weight types that decode through a trellis codebook instead of plain bit unpacking:

| Type | bpw | Group | Shape | Where |
| --- | --- | --- | --- | --- |
| `TQ2_T`  (`tq2_t`,  144) | 2.125 | 128 | 128 weights from one 15-bit trellis state | CPU + Vulkan |
| `TQP5`   (`tqp5`,   147) | 2.75  | 128 | 64 packed chunks, K=5 bits each         | CPU + Vulkan |
| `TQP6`   (`tqp6`,   148) | 3.25  | 128 | 64 packed chunks, K=6 bits each         | CPU + Vulkan |
| `TQP7`   (`tqp7`,   149) | 3.75  | 128 | 64 packed chunks, K=7 bits each         | CPU + Vulkan |

Notes:
- These are **not** the upstream ternaris types (`tq2_0`, `tq3_0`, ...). A model named
  `...-TQ2_0.gguf` is upstream `q2_0`-family; the fork types only come out of *this* build.
- Files must carry `agention.trellis.state_bits = 15` or the loader refuses them. `llama-quantize`
  writes that key now; older trellis files (16-bit states) predate the format and will not load.
- Selectable in `llama-quantize`: whole-file (`llama-quantize in.gguf out.gguf TQ2_T`) or per-tensor
  (`--tensor-type blk.0.attn_q.weight=tqp6`). Requantizing an already-quantized file needs
  `--allow-requantize` and the output is bigger than a native trellis file - these are scratch tests.
- CPU decode is the generic C vec_dot (all arches fall back to it). The x86 SIMD kernels from the
  source branch were not ported: `TQ2_T` on CPU runs ~2 PP t/s on a requan, Vulkan runs ~1100.
- CUDA has no trellis buffers, so trellis tensors land on CPU there. Vulkan is the fast path.
- Vulkan shader side: one generic TQP body parameterized by `TQP_K` (K=5/6/7) drives `tqp.glsl`,
  `dequant_tqp.glsl` and the `mul_mat_vec`/`mul_mm` dispatch, so 5/6/7 share code. `TQ2_T` keeps its
  own LUT (`tq2_t_lut.glsl`). Details in [docs/trellis-port.md](docs/trellis-port.md).
<!-- fork(pp-dev) end -->

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
</table> <!-- fork(align) -->

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// pp backend policy (see --pp-dev): weight ops of prefill-sized batches run on a dedicated device
// instead of the device that holds the weights, which are copied into its compute buffer per split
namespace llama_pp_dev {

// point the scheduler at the backend built on `pp_backend` if `n_tokens` is large enough to pay for
// the weight copies; does nothing when pp_backend is NULL
void set_offload_backend(ggml_backend_sched_t sched, const std::vector<ggml_backend_t> & backends,
    ggml_backend_dev_t pp_backend, uint32_t n_tokens);

// free the compute buffer of the pp backend when the ubatch does not use it, so the memory goes
// back to the device between prefill bursts. gated by GGML_PP_LAZY_BUFFER, `force` also releases
// for prefill-sized batches (used once after the reserve). returns the number of bytes released
size_t release_buffer(ggml_backend_sched_t sched, const std::vector<ggml_backend_t> & backends,
    ggml_backend_dev_t pp_backend, uint32_t n_tokens, bool force);

// a backend may own private scratch buffers that the scheduler does not size (the Vulkan prealloc
// buffers). add their estimate for `gf` to `sizes`, the per-backend numbers the memory fit uses in
// no-alloc mode. GGML_VK_SCRATCH_ESTIMATE=0 turns it off
void add_reserved_scratch(const struct ggml_cgraph * gf, const std::vector<ggml_backend_t> & backends,
    std::vector<size_t> & sizes);

// GGML_PP_LAZY_BUFFER is set: the pp buffer may be released on purpose, so its size is not fixed
bool lazy_buffer_on();

// GGML_PP_LAZY_KEEP_RESERVE is set: keep the buffer that the reserve planned instead of releasing
// it there. releasing it makes the first prefill ubatch plan a smaller buffer after other models
// loaded, which measured slower on a device shared with a draft model
bool lazy_keep_reserve();

// value-based on purpose: an env var set to an empty string is still "set", and a batch `set VAR=`
// that keeps the trailing space is easy to get wrong. GGML_PP_NORESV_FIX=1 keeps the old behavior
bool rearm_after_reserve();

// build the tensor buft overrides that keep the weights of every layer running on `pp_dev` inside
// that device's own buffer type, followed by `user_overrides`. out_strings must stay alive next to
// out_overrides - it holds the patterns they point at. returns false when nothing was built (no
// pp device, or no layer on it) and true when the caller must install out_overrides.data()
bool build_resident_overrides(ggml_backend_dev_t pp_dev, int n_layer_all,
    const std::function<ggml_backend_dev_t(int)> & layer_dev,
    const llama_model_tensor_buft_override * user_overrides,
    std::vector<std::string> & out_strings,
    std::vector<llama_model_tensor_buft_override> & out_overrides);

} // namespace llama_pp_dev

#include "llama-pp-dev.h"

#include "llama-impl.h"

#include <cstdlib>

// smallest ubatch that is still worth running on the pp backend. the forced offload copies the
// weights of every offloaded op to the pp backend, which costs the same per ubatch no matter its
// size, so only prefill-sized batches can pay for it. decode batches (1 token, or a few with
// speculative decoding) belong on the device that owns the weights
static constexpr uint32_t PP_BACKEND_MIN_BATCH = 32;

namespace llama_pp_dev {

void set_offload_backend(ggml_backend_sched_t sched, const std::vector<ggml_backend_t> & backends,
    ggml_backend_dev_t pp_backend, uint32_t n_tokens) {
    if (!pp_backend) {
        return;
    }

    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend) == pp_backend) {
            ggml_backend_sched_set_offload_backend(sched, n_tokens >= PP_BACKEND_MIN_BATCH ? backend : nullptr);
            return;
        }
    }

    LLAMA_LOG_WARN("%s: %s is not used by this context, ignoring\n", __func__, ggml_backend_dev_name(pp_backend));
}

void add_reserved_scratch(const struct ggml_cgraph * gf, const std::vector<ggml_backend_t> & backends,
    std::vector<size_t> & sizes) {
    if (!gf) {
        return;
    }
    const char * env = getenv("GGML_VK_SCRATCH_ESTIMATE");
    if (env != nullptr && env[0] == '0') {
        return;
    }

    typedef void (* estimate_scratch_t)(ggml_backend_t, const struct ggml_cgraph *, size_t *);

    for (size_t i = 0; i < backends.size() && i < sizes.size(); i++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
        if (!dev) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (!reg) {
            continue;
        }
        auto * fn = (estimate_scratch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_estimate_scratch");
        if (!fn) {
            continue;
        }

        size_t est[2] = {0, 0};
        fn(backends[i], gf, est);
        const size_t total = est[0] + est[1];
        if (total == 0) {
            continue;
        }

        sizes[i] += total;
        LLAMA_LOG_INFO("%s: %s private scratch estimate = %.2f MiB (x %.2f MiB, y %.2f MiB)\n", __func__,
            ggml_backend_dev_name(dev), total / 1024.0 / 1024.0, est[0] / 1024.0 / 1024.0, est[1] / 1024.0 / 1024.0);
    }
}

bool lazy_buffer_on() {
    return getenv("GGML_PP_LAZY_BUFFER") != nullptr;
}

bool lazy_keep_reserve() {
    return getenv("GGML_PP_LAZY_KEEP_RESERVE") != nullptr;
}

size_t release_buffer(ggml_backend_sched_t sched, const std::vector<ggml_backend_t> & backends,
    ggml_backend_dev_t pp_backend, uint32_t n_tokens, bool force) {
    if (!pp_backend || !lazy_buffer_on()) {
        return 0;
    }

    if (force && lazy_keep_reserve()) {
        return 0;
    }

    // a prefill ubatch uses the buffer, so only batches that keep pp-dev off may release it
    if (!force && n_tokens >= PP_BACKEND_MIN_BATCH) {
        return 0;
    }

    // the buffer may hold tensors of the graph when pp-dev was dropped, keep it then
    if (!force && ggml_backend_sched_offload_backend_disabled(sched)) {
        return 0;
    }

    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend) == pp_backend) {
            return ggml_backend_sched_release_buffer(sched, backend);
        }
    }

    return 0;
}

// see the declaration comment in llama-pp-dev.h
bool build_resident_overrides(ggml_backend_dev_t pp_dev, int n_layer_all,
    const std::function<ggml_backend_dev_t(int)> & layer_dev,
    const llama_model_tensor_buft_override * user_overrides,
    std::vector<std::string> & out_strings,
    std::vector<llama_model_tensor_buft_override> & out_overrides) {

    if (!pp_dev) {
        return false;
    }

    size_t n_resident = 0;
    for (int il = 0; il < n_layer_all; ++il) {
        if (layer_dev(il) == pp_dev) {
            n_resident++;
        }
    }

    if (n_resident == 0) {
        LLAMA_LOG_WARN("%s: no layer is assigned to device %s, no weights kept resident\n",
            __func__, ggml_backend_dev_name(pp_dev));
        return false;
    }

    auto * buft = ggml_backend_dev_buffer_type(pp_dev);

    // the overrides point into out_strings, so fill it first and only then take the pointers
    out_strings.clear();
    out_strings.reserve(n_resident);
    for (int il = 0; il < n_layer_all; ++il) {
        if (layer_dev(il) == pp_dev) {
            out_strings.push_back(format("blk\\.%d\\.", il));
        }
    }

    out_overrides.clear();
    out_overrides.reserve(n_resident + (user_overrides != nullptr ? n_layer_all : 0) + 1);
    for (const auto & pattern : out_strings) {
        out_overrides.push_back({ pattern.c_str(), buft });
    }

    // the user overrides come after, so they still apply to all other tensors
    if (user_overrides != nullptr) {
        for (const llama_model_tensor_buft_override * o = user_overrides; o->pattern != nullptr; ++o) {
            out_overrides.push_back(*o);
        }
    }
    out_overrides.push_back({ nullptr, nullptr });

    LLAMA_LOG_INFO("%s: keeping the weights of %zu layers in %s\n", __func__, n_resident,
        ggml_backend_buft_name(buft));

    return true;
}

bool rearm_after_reserve() {
    const char * no_resv_fix = getenv("GGML_PP_NORESV_FIX");
    return no_resv_fix == NULL || no_resv_fix[0] != '1';
}

} // namespace llama_pp_dev

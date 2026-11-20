#include "pp-dev.h"

#include "log.h"

#include <stdexcept>

std::vector<common_arg> common_pp_dev_get_args() {
    std::vector<common_arg> args;

    args.push_back(common_arg(
        {"--pp-dev"}, "DEVICE",
        "device that should run prefill (e.g. CUDA0)\n"
        "weight ops of prefill batches (batch size >= 32) run on it,\n"
        "the weights are copied to this device on every such batch, wherever they are stored\n"
        "decode (n_tokens = 1) is not affected",
        [](common_params & params, const std::string & value) {
            auto devices = parse_device_list(value);
            // parse_device_list pushes nullptr at back so devices is length 2 for single device.
            if (devices.size() > 2) {
                throw std::invalid_argument("only one device may be specified for --pp-dev");
            }
            params.pp_dev = devices.front();
        }
    ).set_env("LLAMA_ARG_PP_DEV"));

    args.push_back(common_arg(
        {"--pp-dev-resident"},
        "keep the weights of the layers that --pp-dev owns in its own VRAM\n"
        "the layers are the ones the layer split assigns to the pp device (-ts/--tensor-split)\n"
        "so they are read in place instead of being copied on every prefill batch",
        [](common_params & params) {
            params.pp_dev_resident = true;
        }
    ).set_env("LLAMA_ARG_PP_DEV_RESIDENT"));

    return args;
}

void common_pp_dev_apply_model_params(common_params & params, llama_model_params & mparams) {
    if (params.pp_dev == nullptr) {
        return;
    }

    // fork(pp-dev) begin
    // the pp device copies the weights of every prefill batch into its own compute buffer, so the
    // model device does not need to hold them in its VRAM. keep them in host memory unless the user
    // picked -ot overrides themselves
    if (!params.pp_dev_resident) {
        bool has_override = false;
        for (const auto & override : params.tensor_buft_overrides) {
            if (override.pattern != nullptr) {
                has_override = true;
                break;
            }
        }

        if (!has_override) {
            static const char * pattern = ".*";
            llama_model_tensor_buft_override cpu_override = { pattern, ggml_backend_cpu_buffer_type() };

            if (params.tensor_buft_overrides.empty()) {
                params.tensor_buft_overrides.push_back(cpu_override);
                params.tensor_buft_overrides.push_back({ nullptr, nullptr });
            } else {
                // the vector is already padded with empty patterns, use the first free slot
                for (auto & override : params.tensor_buft_overrides) {
                    if (override.pattern == nullptr) {
                        override = cpu_override;
                        break;
                    }
                }
            }

            COM_INF("%s", "pp_device: no -ot/--override-tensor overrides, using .*=CPU by default\n");
        }
    }
    // fork(pp-dev) end

    COM_INF("pp_device = %s (%s)\n", ggml_backend_dev_name(params.pp_dev), ggml_backend_dev_description(params.pp_dev));

    if (params.n_gpu_layers != 0) {
        COM_WRN("%s", "--pp-dev copies the weights of offloaded layers to the prefill device on every prefill batch\n");
    }

    if (params.pp_dev_resident) {
        mparams.pp_dev_resident = params.pp_dev;
    }
}

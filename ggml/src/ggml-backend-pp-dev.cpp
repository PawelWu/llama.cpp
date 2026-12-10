#include "ggml-backend-pp-dev.h"

#include <cstdlib>
#include <cstring>

// batch size of an op, used to tell prefill-sized work apart from decode-sized work:
// attention and norms scale with the number of rows, mul_mat with its second dimension
int ggml_backend_pp_dev_op_batch_size(const struct ggml_tensor * tensor) {
    switch (tensor->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return (int) tensor->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return (int) tensor->ne[2];
        default:
            return (int) ggml_nrows(tensor);
    }
}

// prefill-sized batches only. decode keeps running on the backend that owns the weights,
// where the batch is too small for a weight copy to pay for itself
static const int pp_dev_min_batch = 32;

// GGML_PP_NO_FA=1 leaves flash attention with the KV cache owner, to A/B the K/V cache copy
// that forcing pays per ubatch (the cache lives on the layer device, not on pp)
bool ggml_backend_pp_dev_force_flash_attn(ggml_backend_t backend, const struct ggml_tensor * tensor) {
    static const bool force_fa = std::getenv("GGML_PP_NO_FA") == NULL;

    if (!force_fa || tensor->op != GGML_OP_FLASH_ATTN_EXT || ggml_backend_pp_dev_op_batch_size(tensor) < pp_dev_min_batch) {
        return false;
    }
    return ggml_backend_supports_op(backend, tensor);
}

// rms norm has no weight source (eps is an op param), so it follows its input tensor onto the
// device holding that tensor. for prefill-sized batches its output would then be copied once per
// consumer on the pp backend, so run the op there instead
bool ggml_backend_pp_dev_force_rms_norm(ggml_backend_t backend, const struct ggml_tensor * tensor) {
    // GGML_PP_NO_NORM=1 leaves rms norm with its input, to A/B the split count on one binary
    static const bool force_norm = std::getenv("GGML_PP_NO_NORM") == NULL;

    if (!force_norm || tensor->op != GGML_OP_RMS_NORM || ggml_backend_pp_dev_op_batch_size(tensor) < pp_dev_min_batch) {
        return false;
    }
    return ggml_backend_supports_op(backend, tensor);
}

int ggml_backend_pp_dev_tensor_layer(const char * name) {
    if (name == nullptr) {
        return -1;
    }

    if (strncmp(name, "blk.", 4) == 0) {
        return (int) strtol(name + 4, nullptr, 10);
    }

    // ops named by the graph callback carry the layer as a "-<n>" suffix
    const char * dash = strrchr(name, '-');
    if (dash == nullptr || dash[1] == '\0') {
        return -1;
    }

    char * end = nullptr;
    const long layer = strtol(dash + 1, &end, 10);
    if (end == nullptr || *end != '\0') {
        return -1;
    }

    return (int) layer;
}

// two banks give the pp backend one compute buffer per layer parity, so the weights of the next
// layer can be uploaded before this one is done. off by default: both banks submit to the same
// device queue, so a wait on one drains the other and the upload does not overlap with anything
bool ggml_backend_pp_dev_two_banks() {
    static const bool two_banks = getenv("GGML_PP_TWO_BANKS") != nullptr;
    return two_banks;
}

// ops that read weights: for prefill-sized batches the weights are copied into the compute buffer
// of the pp backend once per graph split and reused by ggml-alloc, which is cheaper than keeping
// the whole prefill on the device that owns the weights
bool ggml_backend_pp_dev_force_weighted_op(ggml_backend_t backend, const struct ggml_tensor * tensor) {
    // fork(pp-dev) begin
    // expert weights are the bulk of a MoE model, so copying them into the pp backend once per
    // prefill batch costs more than the compute it buys: MUL_MAT_ID stays on the expert device.
    // GGML_PP_MID=1 puts the old rule back and runs it on the pp backend like other weight ops
    static const bool force_mul_mat_id = std::getenv("GGML_PP_MID") != NULL;

    if (tensor->op == GGML_OP_MUL_MAT_ID && !force_mul_mat_id) {
        return false;
    }
    // fork(pp-dev) end

    if (ggml_backend_pp_dev_op_batch_size(tensor) < pp_dev_min_batch) {
        return false;
    }
    return ggml_backend_supports_op(backend, tensor) && ggml_backend_offload_op(backend, tensor);
}

#include "ggml-vulkan-common.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// host-stage decision for the MULTI_DEVICE path of ggml_vk_buffer_copy: whether the mapped host
// pointer of the source buffer may be read by the CPU, instead of staging through the GPU.
// uncached host-visible UMA memory reads back at about 100 MB/s on the CPU, so only cached (pinned)
// sources take the direct path - they also leave the src queue alone, which matters when several
// devices copy at once. off by default; GGML_VK_HOST_STAGE=1 turns it on
bool ggml_vk_pp_dev_host_stage(const vk_buffer & src) {
    static const bool host_stage = []() {
        const char * env = std::getenv("GGML_VK_HOST_STAGE");
        return env != NULL && std::atoi(env) != 0;
    }();

    if (!host_stage) {
        return false;
    }

    const bool src_cached  = !!(src->memory_property_flags & vk::MemoryPropertyFlagBits::eHostCached);
    const bool src_visible = !!(src->memory_property_flags & vk::MemoryPropertyFlagBits::eHostVisible);

    return src_cached && src_visible;
}

// fork(pp-dev) begin: memory-type and cross-device copy profile
//
// the pp-dev weight copy reads the model buffer from the CPU on every prefill ubatch, so the
// memory type of that buffer decides whether prefill runs at PCIe speed or at write-combined
// speed. print the types once per allocation, and the copy rate in chunks.

static const char * pp_dev_mem_str(vk::MemoryPropertyFlags f, char * buf, size_t n) {
    snprintf(buf, n, "%s%s%s%s",
            (f & vk::MemoryPropertyFlagBits::eDeviceLocal)  ? "dev " : "",
            (f & vk::MemoryPropertyFlagBits::eHostVisible)  ? "vis " : "",
            (f & vk::MemoryPropertyFlagBits::eHostCoherent) ? "coh " : "",
            (f & vk::MemoryPropertyFlagBits::eHostCached)   ? "cached" : "UNCACHED");
    return buf;
}

void ggml_vk_pp_dev_log_mem(const char * what, size_t size, vk::MemoryPropertyFlags flags) {
    if (size < ((size_t) 1 << 20)) {
        return;
    }
    char f[64];
    GGML_LOG_INFO("pp-dev mem: %s %.1f MiB [%s]\n", what, size / 1048576.0, pp_dev_mem_str(flags, f, sizeof(f)));
}

void ggml_vk_pp_dev_log_mem_types(const vk::PhysicalDevice & pd) {
    const vk::PhysicalDeviceMemoryProperties mp = pd.getMemoryProperties();
    const vk::PhysicalDeviceProperties       pp = pd.getProperties();

    GGML_LOG_INFO("pp-dev mem: %s heaps = %u, types = %u\n", pp.deviceName.data(), mp.memoryHeapCount, mp.memoryTypeCount);
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
        const auto & h = mp.memoryHeaps[i];
        GGML_LOG_INFO("pp-dev mem:   heap %u %.1f MiB%s\n", i, h.size / 1048576.0,
                (h.flags & vk::MemoryHeapFlagBits::eDeviceLocal) ? " device-local" : "");
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        const auto & t = mp.memoryTypes[i];
        char f[64];
        GGML_LOG_INFO("pp-dev mem:   type %u heap %u [%s]\n", i, t.heapIndex, pp_dev_mem_str(t.propertyFlags, f, sizeof(f)));
    }
}

// a discrete heap that is full spills to system memory over PCIe, which costs about two orders
// of magnitude in bandwidth. VK_EXT_memory_budget is a plain physical device query, no need to
// enable it at device creation. budget is 0 when the driver does not implement it.
//
// the usage is the whole process, which includes driver allocations, so a heap can sit over its
// budget without any ggml allocation going there. warn on the first over-budget query and on each
// later growth, not on every query: this runs per prefill ubatch and the usage stays flat for a long
// time, so one line per ubatch buries the rest of the log
void ggml_vk_pp_dev_log_budget(const vk_device & dev, const char * what) {
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget;
    vk::PhysicalDeviceMemoryProperties2         mp;
    mp.pNext = &budget;

    dev->physical_device.getMemoryProperties2(&mp);

    // per device: heap indices mean different heaps on different devices. the driver returns a
    // zero budget for a heap on some queries, so the state changes only while the budget is known
    static vk::DeviceSize warned_usage[8][32] = {};
    vk::DeviceSize * device_warned = dev->idx < 8 ? warned_usage[dev->idx] : warned_usage[0];

    for (uint32_t i = 0; i < mp.memoryProperties.memoryHeapCount; i++) {
        const auto & h = mp.memoryProperties.memoryHeaps[i];
        if (!(h.flags & vk::MemoryHeapFlagBits::eDeviceLocal)) {
            continue;
        }
        const vk::DeviceSize budget_sz = i < budget.heapBudget.size() ? budget.heapBudget[i] : 0;
        const vk::DeviceSize usage_sz  = i < budget.heapUsage.size()  ? budget.heapUsage[i]  : 0;
        GGML_LOG_INFO("pp-dev mem: %s %s heap %u used %.1f / %.1f MiB (%.0f%%)\n", dev->name.c_str(), what, i,
                usage_sz / 1048576.0, h.size / 1048576.0, h.size ? 100.0 * usage_sz / h.size : 0.0);

        if (budget_sz == 0) {
            continue;
        }
        if (usage_sz > budget_sz && usage_sz > device_warned[i]) {
            GGML_LOG_WARN("pp-dev mem: %s %s heap %u over budget (%.1f > %.1f MiB), driver spills to system memory\n",
                    dev->name.c_str(), what, i, usage_sz / 1048576.0, budget_sz / 1048576.0);
            device_warned[i] = usage_sz;
        } else if (usage_sz <= budget_sz) {
            device_warned[i] = 0;
        }
    }
}

// the sync staging buffer is the only large buffer kept for transfers alone, and it is rebuilt
// on demand. free it when an allocation fails so the memory can go to the buffer instead
bool ggml_vk_pp_dev_reclaim_staging(vk_device & dev) {
    if (dev->sync_staging == nullptr) {
        return false;
    }

    const size_t freed = dev->sync_staging->size;
    ggml_vk_destroy_buffer(dev->sync_staging);
    GGML_LOG_WARN("ggml_vulkan: %s: freed %.1f MiB sync staging buffer to make room\n",
            dev->name.c_str(), freed / 1048576.0);
    return true;
}

// measures host-to-device write speed with and without extra device memory pressure, so an
// oversubscribed heap can be told apart from a slow copy path without loading a model.
// GGML_VK_PP_DEV_VRAM_TEST_MB=<n> allocates n MiB after the baseline measurement.
void ggml_vk_pp_dev_vram_test(vk_device & dev) {
    const char * env = std::getenv("GGML_VK_PP_DEV_VRAM_TEST_MB");
    if (env == NULL) {
        return;
    }
    const size_t press_mb = (size_t) std::atoll(env);
    if (press_mb == 0) {
        return;
    }

    const size_t n = (size_t) 256 << 20;
    std::vector<uint8_t> host(n, 0x5a);
    vk_buffer buf = ggml_vk_create_buffer_device(dev, n);
    if (!buf) {
        GGML_LOG_WARN("pp-dev vram test: %s could not allocate the test buffer\n", dev->name.c_str());
        return;
    }

    auto run = [&](const char * what) {
        const int64_t t0 = ggml_time_us();
        ggml_vk_buffer_write(buf, 0, host.data(), n);
        const int64_t dt = ggml_time_us() - t0;
        GGML_LOG_INFO("pp-dev vram test: %s %s 256 MiB write %.1f ms (%.0f MB/s)\n", dev->name.c_str(), what,
                dt / 1000.0, dt > 0 ? (double) n / dt : 0.0);
        ggml_vk_pp_dev_log_budget(dev, what);
    };

    run("warmup");
    run("baseline");

    std::vector<vk_buffer> pressure;
    const size_t step_mb = 128;
    for (size_t i = 0; i < press_mb / step_mb; i++) {
        vk_buffer b = ggml_vk_create_buffer_device(dev, step_mb << 20);
        if (!b) {
            GGML_LOG_WARN("pp-dev vram test: %s pressure allocation failed after %zu MiB\n", dev->name.c_str(), i * step_mb);
            break;
        }
        pressure.push_back(b);
    }
    GGML_LOG_INFO("pp-dev vram test: %s allocated %zu MiB of pressure\n", dev->name.c_str(), pressure.size() * step_mb);

    run("pressed");

    for (auto & b : pressure) {
        ggml_vk_destroy_buffer(b);
    }
    ggml_vk_destroy_buffer(buf);
}

// sync kinds, one per blocking submit: what the sync waits for decides the fix
// 0 upload (CPU writes staging), 1 readback (CPU reads after the wait), 2 memset, 3 GPU only (copy or barrier)
static struct {
    int64_t  memcpy_us = 0;
    int64_t  wait_us   = 0;
    uint64_t bytes     = 0;
    uint64_t n_copy    = 0;
    uint64_t n_staged  = 0;
    uint64_t n_sync    = 0;
    uint64_t n_kind[4] = {};
    uint64_t b_kind[4] = {};
    int64_t  t_last_us = 0;
    vk_device dst;
} pp_prof;

// off by default: a healthy run prints about 50 lines per prefill ubatch, which is too much for
// normal use. GGML_VK_PP_DEV_PROFILE=1 turns the copy rate and the slow-copy warning on
static bool pp_dev_profile_on() {
    static const bool on = []() {
        const char * env = std::getenv("GGML_VK_PP_DEV_PROFILE");
        return env != NULL && std::atoi(env) != 0;
    }();
    return on;
}

static void pp_dev_profile_dump() {
    const int64_t now = ggml_time_us();
    if (pp_prof.t_last_us == 0) {
        pp_prof.t_last_us = now;
        return;
    }
    if (pp_prof.bytes < ((uint64_t) 512 << 20) && now - pp_prof.t_last_us < 2000000) {
        return;
    }

    // the blocking syncs counted below also run when nothing is copied between devices, so a window
    // without a single cross-device copy is not a pp-dev window: report nothing
    if (pp_prof.n_copy > 0) {
        const int64_t total_us = pp_prof.memcpy_us + pp_prof.wait_us;
        GGML_LOG_INFO("pp-dev copy: %" PRIu64 " xdev copies (%" PRIu64 " staged) %.1f MiB, %" PRIu64 " syncs, memcpy %.1f ms, wait %.1f ms, %.0f MB/s\n",
                pp_prof.n_copy, pp_prof.n_staged, pp_prof.bytes / 1048576.0, pp_prof.n_sync,
                pp_prof.memcpy_us / 1000.0, pp_prof.wait_us / 1000.0,
                total_us > 0 ? (double) pp_prof.bytes / total_us : 0.0);

        if (pp_prof.dst) {
            ggml_vk_pp_dev_log_budget(pp_prof.dst, "copy dst");
        }
    }

    if (pp_prof.n_sync > 0) {
        GGML_LOG_INFO("pp-dev sync: %" PRIu64 " syncs, up %" PRIu64 " (%.1f MiB), down %" PRIu64 " (%.1f MiB), memset %" PRIu64 ", gpu %" PRIu64 "\n",
                pp_prof.n_sync, pp_prof.n_kind[0], pp_prof.b_kind[0] / 1048576.0,
                pp_prof.n_kind[1], pp_prof.b_kind[1] / 1048576.0, pp_prof.n_kind[2], pp_prof.n_kind[3]);
    }

    pp_prof.memcpy_us = 0;
    pp_prof.wait_us   = 0;
    pp_prof.bytes     = 0;
    pp_prof.n_copy    = 0;
    pp_prof.n_staged  = 0;
    pp_prof.n_sync    = 0;
    memset(pp_prof.n_kind, 0, sizeof(pp_prof.n_kind));
    memset(pp_prof.b_kind, 0, sizeof(pp_prof.b_kind));
    pp_prof.t_last_us = now;
}

void ggml_vk_pp_dev_profile_sync(int kind, size_t bytes, int64_t memcpy_us, int64_t wait_us) {
    if (!pp_dev_profile_on()) {
        return;
    }

    pp_prof.memcpy_us += memcpy_us;
    pp_prof.wait_us   += wait_us;
    pp_prof.n_sync++;
    if (kind >= 0 && kind < 4) {
        pp_prof.n_kind[kind]++;
        pp_prof.b_kind[kind] += bytes;
    }
    pp_dev_profile_dump();
}

void ggml_vk_pp_dev_profile_copy(const vk_device & dst, size_t bytes, bool host_stage, int64_t us) {
    static uint64_t n_slow = 0;

    if (!pp_dev_profile_on()) {
        return;
    }

    pp_prof.dst = dst;
    pp_prof.bytes += bytes;
    pp_prof.n_copy++;
    if (!host_stage) {
        pp_prof.n_staged++;
    }

    // a healthy weight copy runs at GB/s; anything under 300 MB/s is the prefill stall
    if (bytes >= ((size_t) 1 << 20) && us > 0 && (double) bytes / us < 300.0 && n_slow < 20) {
        n_slow++;
        GGML_LOG_WARN("pp-dev copy: slow xdev copy %.1f MiB in %.1f ms (%.0f MB/s), host_stage = %d\n",
                bytes / 1048576.0, us / 1000.0, (double) bytes / us, (int) host_stage);
    }

    pp_dev_profile_dump();
}
// fork(pp-dev) end

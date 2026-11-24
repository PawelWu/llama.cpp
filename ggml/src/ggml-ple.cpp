#include "ggml-ple.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <list>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <queue>
#include <functional>
#include <algorithm>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

// ---------- LRU Cache ----------

struct lru_cache {
    struct entry {
        uint32_t row;
        std::vector<uint8_t> data;
        std::list<uint32_t>::iterator lru_it;
    };

    size_t capacity;          // max entries
    size_t row_size;
    std::unordered_map<uint32_t, entry> map;
    std::list<uint32_t> lru;  // front = MRU, back = LRU
    std::mutex mtx;

    lru_cache(size_t capacity_, size_t row_size_) : capacity(capacity_), row_size(row_size_) {}

    // Try get row; returns true if hit, false if miss (caller must load)
    bool get(uint32_t row, void *dst) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(row);
        if (it == map.end()) return false;
        // Move to MRU
        lru.erase(it->second.lru_it);
        lru.push_front(row);
        it->second.lru_it = lru.begin();
        memcpy(dst, it->second.data.data(), row_size);
        return true;
    }

    // Put row into cache (caller ensures not present)
    void put(uint32_t row, const void *src) {
        std::lock_guard<std::mutex> lock(mtx);
        if (map.size() >= capacity) {
            // Evict LRU
            uint32_t evict = lru.back();
            lru.pop_back();
            map.erase(evict);
        }
        lru.push_front(row);
        entry e;
        e.data.assign(static_cast<const uint8_t *>(src), static_cast<const uint8_t *>(src) + row_size);
        e.lru_it = lru.begin();
        map.emplace(row, std::move(e));
    }
};

// ---------- Thread Pool ----------

struct thread_pool {
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;
    std::mutex queue_mtx;
    std::condition_variable cv;
    std::atomic<bool> stop{false};

    explicit thread_pool(int n_threads) {
        workers.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker_loop(); });
        }
    }

    ~thread_pool() {
        stop = true;
        cv.notify_all();
        for (auto &t : workers) if (t.joinable()) t.join();
    }

    void enqueue(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(queue_mtx);
            tasks.push(std::move(task));
        }
        cv.notify_one();
    }

    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(queue_mtx);
                cv.wait(lock, [this] { return stop || !tasks.empty(); });
                if (stop && tasks.empty()) return;
                task = std::move(tasks.front());
                tasks.pop();
            }
            task();
        }
    }
};

// ---------- PLE Loader ----------

struct ple_loader {
    // File
    std::string path;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    size_t file_size = 0;

    // Geometry
    size_t data_offset = 0; // byte offset of row 0 within the file
    size_t n_rows = 0;
    size_t row_size = 0;

    // Cache
    lru_cache cache;

    // Thread pool
    thread_pool pool;

    ple_loader(size_t n_rows_, size_t row_size_, size_t cache_mb, int n_threads)
        : n_rows(n_rows_), row_size(row_size_),
          cache((cache_mb * 1024 * 1024) / row_size_, row_size_),
          pool(n_threads) {}
};

// one file handle per I/O thread: a handle carries a single internal completion event,
// so overlapped reads from many threads on one handle can be reported as completed when
// they are still pending
#ifdef _WIN32
struct ple_thread_file {
    HANDLE h = INVALID_HANDLE_VALUE;
    ~ple_thread_file() {
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
    }
};

static thread_local ple_thread_file tl_file;

static HANDLE ple_thread_handle(ple_loader *pl) {
    if (tl_file.h == INVALID_HANDLE_VALUE) {
        tl_file.h = CreateFileA(pl->path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
    }
    return tl_file.h;
}
#endif

// Read single row synchronously
static bool ple_read_row(ple_loader *pl, uint32_t row, void *dst) {
    const uint64_t byte_off = (uint64_t) pl->data_offset + (uint64_t) row * pl->row_size;
#ifdef _WIN32
    const HANDLE h = ple_thread_handle(pl);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    OVERLAPPED ol = {};
    ol.Offset     = (DWORD)(byte_off & 0xFFFFFFFFu);
    ol.OffsetHigh = (DWORD)(byte_off >> 32);
    DWORD read = 0;
    const BOOL ok = ReadFile(h, dst, (DWORD) pl->row_size, &read, &ol);
    // a nonzero return does NOT mean completion: ReadFile can return TRUE with
    // read == 0 while the request is still pending. unless the count is already final,
    // the result must be waited for, or the kernel writes into our buffer after we
    // are done with it
    if (!ok || read != (DWORD) pl->row_size) {
        read = 0;
        if (!GetOverlappedResult(h, &ol, &read, TRUE)) {
            GGML_LOG_ERROR("%s: row %u off %llu read failed err=%u\n",
                           __func__, row, (unsigned long long) byte_off, GetLastError());
            return false;
        }
    }
    if (read != (DWORD) pl->row_size) {
        GGML_LOG_ERROR("%s: row %u off %llu short read %lu\n",
                       __func__, row, (unsigned long long) byte_off, read);
        return false;
    }
#else
    ssize_t read = pread(pl->fd, dst, pl->row_size, (off_t) byte_off);
    if (read != (ssize_t)pl->row_size) return false;
#endif
    return true;
}

ple_loader *ple_loader_init(const char *path, size_t data_offset, size_t n_rows, size_t row_size,
                            size_t cache_mb, int n_threads) {
    if (n_threads <= 0) n_threads = 64;
    if (cache_mb == 0) cache_mb = 180;

    ple_loader *pl = new ple_loader(n_rows, row_size, cache_mb, n_threads);
    pl->path       = path;
    pl->data_offset = data_offset;

#ifdef _WIN32
    pl->file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (pl->file == INVALID_HANDLE_VALUE) {
        delete pl;
        return nullptr;
    }
    LARGE_INTEGER sz;
    GetFileSizeEx(pl->file, &sz);
    pl->file_size = (size_t)sz.QuadPart;
#else
    pl->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (pl->fd < 0) {
        delete pl;
        return nullptr;
    }
    struct stat st;
    fstat(pl->fd, &st);
    pl->file_size = (size_t)st.st_size;
#endif

    // Validate file size
    if (pl->file_size < data_offset + n_rows * row_size) {
        ple_loader_free(pl);
        return nullptr;
    }

    return pl;
}

void ple_get_rows(ple_loader *pl, const uint32_t *rows, size_t n_rows, void *dst) {
    if (n_rows == 0 || !pl) return;

    uint8_t *dst_bytes = static_cast<uint8_t *>(dst);
    const size_t row_size = pl->row_size;

    // dedup: slot[i] = -1 for cache hits, else index of the unique row to load for it
    std::vector<int32_t> slot(n_rows, -1);
    std::vector<uint32_t> uniq;
    uniq.reserve(n_rows);
    std::unordered_map<uint32_t, size_t> uniq_pos;

    for (size_t i = 0; i < n_rows; ++i) {
        uint32_t row = rows[i];
        if (row >= pl->n_rows) row = 0;  // clamp to valid range
        if (pl->cache.get(row, dst_bytes + i * row_size)) {
            continue;
        }
        auto it = uniq_pos.find(row);
        if (it != uniq_pos.end()) {
            slot[i] = (int32_t) it->second;
            continue;
        }
        slot[i] = (int32_t) uniq.size();
        uniq_pos.emplace(row, uniq.size());
        uniq.push_back(row);
    }

    if (uniq.empty()) return;

    std::vector<uint8_t> tmp(uniq.size() * row_size, 0);
    const size_t n_uniq = uniq.size();

    std::mutex done_mtx;
    std::condition_variable done_cv;
    size_t completed = 0;
    bool has_error = false;

    for (size_t j = 0; j < n_uniq; ++j) {
        const uint32_t row = uniq[j];
        uint8_t *row_dst = tmp.data() + j * row_size;

        pl->pool.enqueue([pl, row, row_dst, &done_mtx, &done_cv, &completed, &has_error, n_uniq]() {
            const bool ok = ple_read_row(pl, row, row_dst);
            if (ok) {
                pl->cache.put(row, row_dst);
            }
            {
                std::lock_guard<std::mutex> lock(done_mtx);
                if (!ok) {
                    has_error = true;
                }
                if (++completed == n_uniq) {
                    // notify under the lock so get_rows cannot return, and
                    // destroy done_cv, while the last worker is still notifying
                    done_cv.notify_all();
                }
            }
        });
    }

    {
        std::unique_lock<std::mutex> lock(done_mtx);
        done_cv.wait(lock, [&] { return completed >= n_uniq; });
    }

    // scatter loaded rows to every requested position
    for (size_t i = 0; i < n_rows; ++i) {
        if (slot[i] >= 0) {
            memcpy(dst_bytes + i * row_size, tmp.data() + slot[i] * row_size, row_size);
        }
    }

    if (has_error) {
        GGML_LOG_ERROR("%s: some PLE row reads failed, rows left zeroed\n", __func__);
    }
}

void ple_loader_free(ple_loader *pl) {
    if (!pl) return;
#ifdef _WIN32
    if (pl->file != INVALID_HANDLE_VALUE) CloseHandle(pl->file);
#else
    if (pl->fd >= 0) close(pl->fd);
#endif
    delete pl;
}
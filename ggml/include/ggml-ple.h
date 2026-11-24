#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for PLE loader
typedef struct ple_loader ple_loader;

// Initialize PLE loader with direct I/O + LRU row cache
//   path: path to PLE file (raw rows, fixed row_size)
//   data_offset: byte offset of row 0 within the file (e.g. tensor data offset in a GGUF)
//   n_rows: total number of rows in file
//   row_size: bytes per row
//   cache_mb: LRU cache size in MB (default 180)
//   n_threads: I/O thread pool size (default 64)
// Returns: handle or NULL on failure
GGML_API ple_loader * ple_loader_init(const char *path, size_t data_offset, size_t n_rows, size_t row_size,
                                      size_t cache_mb, int n_threads);

// Fetch multiple rows into a contiguous destination buffer
//   pl: loader handle
//   rows: array of row indices (uint32_t)
//   n_rows: number of rows to fetch
//   dst: pre-allocated buffer of size n_rows * row_size
// Thread-safe. Blocks until all rows are available.
GGML_API void ple_get_rows(ple_loader *pl, const uint32_t *rows, size_t n_rows, void *dst);

// Clean up loader: stop threads, free cache, close file
GGML_API void ple_loader_free(ple_loader *pl);

#ifdef __cplusplus
}
#endif
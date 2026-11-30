// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
/* Native arm64 macOS: the runtime's C code allocates from a heap in the guest's low range
 * (src/runtime_memory/low.c), where Linux's non-PIE brk heap puts it by itself (probe.c's
 * mallopt). The guest keeps 40 bits of the pointers it is given (thread handles, TLS blocks,
 * mutexes), and macOS's allocator returns addresses above that. Only the runtime's C sources
 * see these names; pointers from the system allocator (strdup, realpath, ...) are still freed
 * correctly. */
#ifndef BINE_RUNTIME_HEAP_H
#define BINE_RUNTIME_HEAP_H
#if defined(__APPLE__) && defined(__aarch64__) && !defined(__cplusplus)
#include <stddef.h>
#include <stdlib.h>
void *runtime_low_malloc(size_t size);
void *runtime_low_calloc(size_t count, size_t size);
void *runtime_low_realloc(void *p, size_t size);
void *runtime_low_aligned_alloc(size_t alignment, size_t size);
void runtime_low_free(void *p);
#ifndef BINE_LOW_HEAP_IMPL
#define malloc(size) runtime_low_malloc(size)
#define calloc(count, size) runtime_low_calloc(count, size)
#define realloc(p, size) runtime_low_realloc(p, size)
#define aligned_alloc(alignment, size) runtime_low_aligned_alloc(alignment, size)
#define free(p) runtime_low_free(p)
#endif
#endif
#endif

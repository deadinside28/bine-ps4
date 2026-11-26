/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 ABI foundation macros, logging sink, and environment interface (`include/bine/base.h`).
 *
 * Self-contained C99 header (depends only on <stddef.h>, <stdint.h>, <stdlib.h>, <string.h>).
 * Provides cross-platform export attributes, compile-time layout assertions, pointer-slot padding
 * so 32-bit and 64-bit ABI structs share identical offsets/sizes, and host-independent
 * logging / environment interfaces for frontend and plugin modules.
 */
#ifndef BINE_BASE_H
#define BINE_BASE_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BINE_BASE_ABI_VERSION 1u

/* Cross-platform symbol export macro. */
#if defined(_WIN32)
#ifdef __cplusplus
#define BINE_API_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_API_EXPORT __declspec(dllexport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#ifdef __cplusplus
#define BINE_API_EXPORT extern "C" __attribute__((visibility("default")))
#else
#define BINE_API_EXPORT __attribute__((visibility("default")))
#endif
#else
#ifdef __cplusplus
#define BINE_API_EXPORT extern "C"
#else
#define BINE_API_EXPORT
#endif
#endif

#ifdef __cplusplus
#define BINE_EXTERN_C_BEGIN extern "C" {
#define BINE_EXTERN_C_END }
#else
#define BINE_EXTERN_C_BEGIN
#define BINE_EXTERN_C_END
#endif

/* Compile-time assertion usable in C99, C11, and C++20 without macro line collisions. */
#if defined(__cplusplus)
#define BINE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define BINE_STATIC_ASSERT(cond, msg) void bine_static_assert_ok_(char (*)[(cond) ? 1 : -1])
#endif

/* Portable branch prediction and alignment hints. */
#if defined(__GNUC__) || defined(__clang__)
#define BINE_LIKELY(x) __builtin_expect(!!(x), 1)
#define BINE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define BINE_LIKELY(x) (x)
#define BINE_UNLIKELY(x) (x)
#endif

#if defined(__cplusplus)
#define BINE_ALIGNAS(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_ALIGNAS(n) _Alignas(n)
#elif defined(__GNUC__) || defined(__clang__)
#define BINE_ALIGNAS(n) __attribute__((aligned(n)))
#elif defined(_MSC_VER)
#define BINE_ALIGNAS(n) __declspec(align(n))
#else
#define BINE_ALIGNAS(n)
#endif

/* Identical 8-byte pointer slots on 64-bit and 32-bit targets (Linux i386, Windows x86, x86-64). */
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || \
    defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define BINE_IS_64BIT 1
#define BINE_PTR_FIELD(type, name) type name
#else
#define BINE_IS_64BIT 0
#define BINE_PTR_FIELD(type, name) \
    type name; \
    uint32_t name##_pad32_
#endif

BINE_EXTERN_C_BEGIN

typedef enum BineLogLevel {
    BINE_LOG_TRACE    = 0,
    BINE_LOG_DEBUG    = 1,
    BINE_LOG_INFO     = 2,
    BINE_LOG_WARN     = 3,
    BINE_LOG_ERROR    = 4,
    BINE_LOG_CRITICAL = 5,
    BINE_LOG_OFF      = 6
} BineLogLevel;

typedef enum BineEnvVarKind {
    BINE_ENV_VAR_UNKNOWN      = -1,
    BINE_ENV_VAR_SETTING      = 0,
    BINE_ENV_VAR_TUNING       = 1,
    BINE_ENV_VAR_DEBUG        = 2,
    BINE_ENV_VAR_INTERNAL     = 3,
    BINE_ENV_VAR_BUILD        = 4,
    BINE_ENV_VAR_EXPERIMENTAL = 5
} BineEnvVarKind;

typedef int (*BineLogShouldLogFn)(void *user_data, uint32_t level);
typedef void (*BineLogWriteFn)(void *user_data, uint32_t level, const char *category,
                               const char *file, uint32_t line, const char *message);

/* Host-provided log sink replacing direct inclusion of internal logging headers. */
typedef struct BineLogSink {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineLogShouldLogFn, should_log);
    BINE_PTR_FIELD(BineLogWriteFn, write);
    BINE_PTR_FIELD(void *, user_data);
} BineLogSink;

BINE_STATIC_ASSERT(sizeof(BineLogSink) == 32u, "BineLogSink must be 32 bytes");
BINE_STATIC_ASSERT(offsetof(BineLogSink, should_log) == 8u,
                   "BineLogSink::should_log must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineLogSink, write) == 16u, "BineLogSink::write must be at offset 16");
BINE_STATIC_ASSERT(offsetof(BineLogSink, user_data) == 24u,
                   "BineLogSink::user_data must be at offset 24");

typedef const char *(*BineEnvGetStrFn)(void *user_data, const char *name);
typedef int (*BineEnvGetBoolFn)(void *user_data, const char *name, int default_value);
typedef int64_t (*BineEnvGetIntFn)(void *user_data, const char *name, int64_t fallback);
typedef double (*BineEnvGetFloatFn)(void *user_data, const char *name, double fallback);
typedef int (*BineEnvExperimentBitFn)(void *user_data, uint64_t bit);
typedef int (*BineEnvVarKindFn)(void *user_data, const char *name);
typedef void (*BineEnvApplyPresetsFn)(void *user_data);

/* Host-provided environment / toggle reader replacing direct inclusion of shim/bb_env.h. */
typedef struct BineEnvOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineEnvGetStrFn, get_str);
    BINE_PTR_FIELD(BineEnvGetBoolFn, get_bool);
    BINE_PTR_FIELD(BineEnvGetIntFn, get_int);
    BINE_PTR_FIELD(BineEnvGetFloatFn, get_float);
    BINE_PTR_FIELD(BineEnvExperimentBitFn, experiment_bit);
    BINE_PTR_FIELD(BineEnvVarKindFn, env_var_kind);
    BINE_PTR_FIELD(BineEnvApplyPresetsFn, apply_presets);
    BINE_PTR_FIELD(void *, user_data);
} BineEnvOps;

BINE_STATIC_ASSERT(sizeof(BineEnvOps) == 72u, "BineEnvOps must be 72 bytes");
BINE_STATIC_ASSERT(offsetof(BineEnvOps, get_str) == 8u, "BineEnvOps::get_str must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineEnvOps, apply_presets) == 56u,
                   "BineEnvOps::apply_presets must be at offset 56");
BINE_STATIC_ASSERT(offsetof(BineEnvOps, user_data) == 64u,
                   "BineEnvOps::user_data must be at offset 64");

/* Zero-dependency C99 inline fallbacks when a standalone frontend/plugin reads env directly. */
static inline void bine_base_zero(void *ptr, size_t bytes) {
    unsigned char *p = (unsigned char *)ptr;
    size_t i;
    for (i = 0; i < bytes; ++i) {
        p[i] = 0;
    }
}

static inline void bine_log_sink_init(BineLogSink *sink) {
    if (sink == NULL) {
        return;
    }
    bine_base_zero(sink, sizeof(*sink));
    sink->struct_size = (uint32_t)sizeof(*sink);
    sink->abi_version = BINE_BASE_ABI_VERSION;
}

static inline void bine_env_ops_init(BineEnvOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_BASE_ABI_VERSION;
}

static inline const char *bine_env_get(const BineEnvOps *ops, const char *name) {
    if (name == NULL) {
        return NULL;
    }
    if (ops != NULL && ops->struct_size >= offsetof(BineEnvOps, get_str) + 8u &&
        ops->get_str != NULL) {
        return ops->get_str(ops->user_data, name);
    }
    return getenv(name);
}

static inline int bine_env_on(const BineEnvOps *ops, const char *name) {
    const char *v = bine_env_get(ops, name);
    return v != NULL && v[0] == '1';
}

static inline int bine_env_off(const BineEnvOps *ops, const char *name) {
    const char *v = bine_env_get(ops, name);
    return v != NULL && v[0] == '0';
}

static inline int64_t bine_env_int(const BineEnvOps *ops, const char *name, int64_t fallback) {
    const char *v;
    int hex;
    if (name == NULL) {
        return fallback;
    }
    if (ops != NULL && ops->struct_size >= offsetof(BineEnvOps, get_int) + 8u &&
        ops->get_int != NULL) {
        return ops->get_int(ops->user_data, name, fallback);
    }
    v = getenv(name);
    if (v == NULL || v[0] == '\0') {
        return fallback;
    }
    hex = (v[0] == '0' && (v[1] == 'x' || v[1] == 'X'));
    return (int64_t)strtoll(v, NULL, hex ? 16 : 10);
}

static inline double bine_env_float(const BineEnvOps *ops, const char *name, double fallback) {
    const char *v;
    if (name == NULL) {
        return fallback;
    }
    if (ops != NULL && ops->struct_size >= offsetof(BineEnvOps, get_float) + 8u &&
        ops->get_float != NULL) {
        return ops->get_float(ops->user_data, name, fallback);
    }
    v = getenv(name);
    return (v != NULL && v[0] != '\0') ? strtod(v, NULL) : fallback;
}

BINE_EXTERN_C_END

#endif /* BINE_BASE_H */

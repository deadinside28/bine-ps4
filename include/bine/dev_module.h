/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-dev-sdk: write a PS4 system-library stub (libSce*) in a few lines.
 *
 * Portable C99 entry-point style (works identically on Linux .so and Windows .dll
 * without -rdynamic, __COUNTER__, or __attribute__((constructor))):
 *
 *     #include <bine/dev_module.h>
 *
 *     static BINE_SYSV int64_t foo_init(uint64_t a, uint64_t b) { return 0; }
 *
 *     BINE_DEV_MODULE_EXPORT int BineDevModuleEntry(const BineDevHostApi *host) {
 *         if (!host || host->abi_version != BINE_DEV_MODULE_ABI_VERSION) return -1;
 *         host->register_module("libSceFoo", 1);
 *         host->register_export("libSceFoo", "sceFooInit", (void *)foo_init);
 *         return 0;
 *     }
 *
 * Legacy GNU/Clang constructor style is also preserved below when compiling with
 * GCC/Clang against a host that exports bine_dev_register_*.
 *
 * Build as a shared library and start the game with BB_DEV_MODULES=/path/libfoo.so
 * (or compile the file into bb-probe). The runtime asks registered exports first, so a
 * module may also replace a built-in stub for debugging. No loader table is edited. */
#ifndef BINE_DEV_MODULE_H
#define BINE_DEV_MODULE_H

#include <stddef.h>
#include <stdint.h>

#define BINE_DEV_MODULE_ABI_VERSION 1u
#define BINE_DEV_MODULE_ENTRY_SYMBOL "BineDevModuleEntry"

#if defined(_WIN32)
#ifdef __cplusplus
#define BINE_DEV_MODULE_EXPORT extern "C" __declspec(dllexport)
#else
#define BINE_DEV_MODULE_EXPORT __declspec(dllexport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#ifdef __cplusplus
#define BINE_DEV_MODULE_EXPORT extern "C" __attribute__((visibility("default")))
#else
#define BINE_DEV_MODULE_EXPORT __attribute__((visibility("default")))
#endif
#else
#ifdef __cplusplus
#define BINE_DEV_MODULE_EXPORT extern "C"
#else
#define BINE_DEV_MODULE_EXPORT
#endif
#endif

/* PS4 guest code calls host functions with the System V AMD64 ABI. On x86-64 GCC/Clang
 * the attribute makes that explicit; MSVC (which lacks sysv_abi) and non-x86_64 targets
 * fall back to an empty macro so headers remain parseable everywhere.
 * Note: building a real PS4 guest-callable dev module on Windows x64 requires Clang/MinGW
 * with sysv_abi support; MSVC builds will compile but cannot match SysV register args. */
#if defined(_MSC_VER)
#pragma message("bine/dev_module.h: MSVC lacks sysv_abi; BINE_SYSV is empty (use Clang/MinGW for SysV guest modules)")
#define BINE_SYSV
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define BINE_SYSV __attribute__((sysv_abi))
#else
#define BINE_SYSV
#endif

#ifndef BINE_PTR_FIELD
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || \
    defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define BINE_PTR_FIELD(type, name) type name
#else
#define BINE_PTR_FIELD(type, name) \
    type name; \
    uint32_t name##_pad32_
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*BineDevRegisterModuleFn)(const char *name, uint32_t version);
typedef void (*BineDevRegisterExportFn)(const char *module, const char *symbol, void *function);
typedef void (*BineDevLogStubFn)(const char *module, const char *symbol);

/* Host registration table handed to BineDevModuleEntry() on module load. */
typedef struct BineDevHostApi {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineDevRegisterModuleFn, register_module);
    BINE_PTR_FIELD(BineDevRegisterExportFn, register_export);
    BINE_PTR_FIELD(BineDevLogStubFn, log_stub);
} BineDevHostApi;

typedef int (*BineDevModuleEntryFn)(const BineDevHostApi *host);

#if defined(__cplusplus)
#define BINE_DEV_MOD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_DEV_MOD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define BINE_DEV_MOD_CAT_(a, b) a##b
#define BINE_DEV_MOD_CAT(a, b) BINE_DEV_MOD_CAT_(a, b)
#define BINE_DEV_MOD_STATIC_ASSERT(cond, msg) \
    typedef char BINE_DEV_MOD_CAT(bine_dev_mod_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

BINE_DEV_MOD_STATIC_ASSERT(offsetof(BineDevHostApi, register_module) == 8u,
                           "BineDevHostApi::register_module must follow struct_size/abi_version");
BINE_DEV_MOD_STATIC_ASSERT(sizeof(BineDevHostApi) == 32u,
                           "BineDevHostApi must be 32 bytes without hidden padding");

#undef BINE_DEV_MOD_STATIC_ASSERT

/* Provided by the runtime (src/runtime_dev_module.c) for built-in and constructor-based modules. */
void bine_dev_register_module(const char *name, uint32_t version);
void bine_dev_register_export(const char *module, const char *symbol, void *function);
void bine_dev_log_stub(const char *module, const char *symbol);

#ifdef __cplusplus
}
#endif

#define BINE_DEV_CONCAT_(a, b) a##b
#define BINE_DEV_CONCAT(a, b) BINE_DEV_CONCAT_(a, b)

/* Portable helpers for use inside BineDevModuleEntry(const BineDevHostApi *host). */
#define BINE_DEV_REGISTER_MODULE(host, name, version) \
    do { \
        if ((host) && (host)->register_module) { \
            (host)->register_module(#name, (uint32_t)(version)); \
        } \
    } while (0)

#define BINE_DEV_EXPORT_SYSV(host, module, symbol, fn) \
    do { \
        if ((host) && (host)->register_export) { \
            (host)->register_export(#module, #symbol, (void *)(fn)); \
        } \
    } while (0)

#define BINE_DEV_EXPORT_SYSV_NAME(host, module, name_string, fn) \
    do { \
        if ((host) && (host)->register_export) { \
            (host)->register_export(#module, (name_string), (void *)(fn)); \
        } \
    } while (0)

/* Legacy GCC/Clang constructor macros (preserved for backwards compatibility). */
#if defined(__GNUC__) || defined(__clang__)

/* Names the module in the log; `name` is a bare identifier or a string. Once per module. */
#define BINE_DECLARE_MODULE(name, version) \
    __attribute__((constructor)) static void BINE_DEV_CONCAT(bine_dev_module_, __COUNTER__)(void) { \
        bine_dev_register_module(#name, (uint32_t)(version)); \
    }

#define BINE_EXPORT_SYSV_NAME_(module, name_string, fn, id) \
    __attribute__((constructor)) static void BINE_DEV_CONCAT(bine_dev_export_, id)(void) { \
        bine_dev_register_export(#module, name_string, (void *)(fn)); \
    }

/* Exports `fn` (declared BINE_SYSV) as the guest import named `symbol`. */
#define BINE_EXPORT_SYSV(module, symbol, fn) \
    BINE_EXPORT_SYSV_NAME_(module, #symbol, fn, __COUNTER__)

/* The same by an explicit name or NID string: BINE_EXPORT_SYSV_NAME(libSceFoo, "bzQExy189ZI", fn) */
#define BINE_EXPORT_SYSV_NAME(module, name_string, fn) \
    BINE_EXPORT_SYSV_NAME_(module, name_string, fn, __COUNTER__)

/* A stub that takes any arguments, logs the call (the first few, then every 1000th) and returns
 * `ret_val` in rax. Floating-point returns need a hand-written BINE_SYSV function. */
#define BINE_STUB_LOG(module, symbol, ret_val) \
    static BINE_SYSV int64_t BINE_DEV_CONCAT(bine_stub_, symbol)(void) { \
        bine_dev_log_stub(#module, #symbol); \
        return (int64_t)(ret_val); \
    } \
    BINE_EXPORT_SYSV(module, symbol, BINE_DEV_CONCAT(bine_stub_, symbol))

#endif /* defined(__GNUC__) || defined(__clang__) */

#endif /* BINE_DEV_MODULE_H */

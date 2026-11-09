/* SPDX-FileCopyrightText: Copyright 2026 bbport contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * bine-dev-sdk: write a PS4 system-library stub (libSce*) in a few lines.
 *
 *     #include <bine/dev_module.h>
 *
 *     BINE_DECLARE_MODULE(libSceFoo, 1)
 *
 *     static BINE_SYSV int64_t foo_init(uint64_t a, uint64_t b) { return 0; }
 *     BINE_EXPORT_SYSV(libSceFoo, sceFooInit, foo_init)
 *     BINE_STUB_LOG(libSceFoo, sceFooTerm, 0)   // logs each call, returns 0 (SCE_OK)
 *
 * Build it as a shared library and start the game with BB_DEV_MODULES=/path/libfoo.so (or compile
 * the file into bb-probe).  The runtime asks registered exports first, so a module may also
 * replace a built-in stub for the contributor's debugging.  No loader table is edited.
 *
 * `symbol` is the plain function name, written as a bare identifier.  A guest import whose NID is
 * unknown to the runtime's name list can be exported by NID with BINE_EXPORT_SYSV_NAME(). */
#ifndef BINE_DEV_MODULE_H
#define BINE_DEV_MODULE_H

#include <stdint.h>

/* PS4 guest code calls host functions with the System V AMD64 ABI. The attribute makes that
 * explicit, so a module still links correctly into a build whose default convention differs. */
#define BINE_SYSV __attribute__((sysv_abi))

#ifdef __cplusplus
extern "C" {
#endif

/* Provided by the runtime (src/runtime_dev_module.c). */
void bine_dev_register_module(const char *name, uint32_t version);
void bine_dev_register_export(const char *module, const char *symbol, void *function);
void bine_dev_log_stub(const char *module, const char *symbol);

#ifdef __cplusplus
}
#endif

#define BINE_DEV_CONCAT_(a, b) a##b
#define BINE_DEV_CONCAT(a, b) BINE_DEV_CONCAT_(a, b)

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

#endif

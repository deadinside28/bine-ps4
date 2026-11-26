/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * The mods SDK's API version (docs/MODDING.md, "API versioning").
 *
 * The rule is one-way: the API only grows, and a behavior change or a removal waits for a new
 * version while the old one keeps working.  A manifest without `api` is version 1, so every mod
 * written before the field existed keeps loading.  The runtime and the Lua loader share this
 * header so they cannot disagree about the number. */
#ifndef BINE_MOD_API_H
#define BINE_MOD_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 2: bine.set_inject_param/clear_inject_params and bine.camera_position/camera_forward. */
#define BINE_MOD_API_VERSION 2
#define BINE_MOD_API_MIN 1
#define BINE_MOD_API_INFO_ABI_VERSION 1u

typedef uint32_t BineModApiVersion;

typedef struct BineModApiInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    BineModApiVersion api_version;
    BineModApiVersion api_min;
} BineModApiInfo;

#if defined(__cplusplus)
#define BINE_MOD_API_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_MOD_API_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define BINE_MOD_API_CAT_(a, b) a##b
#define BINE_MOD_API_CAT(a, b) BINE_MOD_API_CAT_(a, b)
#define BINE_MOD_API_STATIC_ASSERT(cond, msg) \
    typedef char BINE_MOD_API_CAT(bine_mod_api_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

BINE_MOD_API_STATIC_ASSERT(sizeof(BineModApiVersion) == 4u,
                           "BineModApiVersion must be 32-bit");
BINE_MOD_API_STATIC_ASSERT(sizeof(BineModApiInfo) == 16u,
                           "BineModApiInfo must have no hidden padding");
BINE_MOD_API_STATIC_ASSERT(offsetof(BineModApiInfo, api_min) == 12u,
                           "BineModApiInfo::api_min must be at offset 12");

#undef BINE_MOD_API_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* BINE_MOD_API_H */

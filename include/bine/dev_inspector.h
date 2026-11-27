/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-dev-sdk: what the v2 shader translator knows about a draw call.
 *
 * Every program the v2 translator builds carries a plan: its role in a frame (scene geometry,
 * sky, full-screen pass, UI), how its pixel shader treats alpha, where the camera matrix is read
 * from, whether the vertex positions come from a bone palette or a per-instance matrix.
 * BineQueryDrawSemantics() returns that knowledge for a (vertex, pixel) program pair, the same
 * pair the frame debugger (F8) lists, so an external tool or a host module can reason about a
 * draw without decoding GCN by hand.
 *
 * The query is answered from the pipelines created so far: a pair that was never drawn (or ran
 * on the old translator, BB_SHADER_V2=off) is unknown and the call returns false.  Call it from
 * any thread; it takes a short lock and never touches the GPU. */
#ifndef BINE_DEV_INSPECTOR_H
#define BINE_DEV_INSPECTOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BINE_DEV_INSPECTOR_ABI_VERSION 1u

/* BineDrawSemanticInfo::vs_role (GcnV2::Plan::VsRole). */
enum {
    BINE_VS_ROLE_UNKNOWN = 0,    /* no POS0 export with a w component */
    BINE_VS_ROLE_SCENE3D = 1,    /* perspective w */
    BINE_VS_ROLE_SKYBOX = 2,     /* POS0.z == POS0.w: geometry on the far plane */
    BINE_VS_ROLE_FULLSCREEN = 3, /* w is 1.0 and only the vertex index feeds the exports */
    BINE_VS_ROLE_UI2D = 4        /* w is 1.0 and vertex attributes feed the exports */
};

/* BineDrawSemanticInfo::ps_role (GcnV2::Plan::PsMaterialClass). */
enum {
    BINE_PS_ROLE_OPAQUE = 0,
    BINE_PS_ROLE_ALPHA_TEST = 1,  /* a kill, or an export to the null target */
    BINE_PS_ROLE_TRANSLUCENT = 2  /* a screen-space sample, or the colour target carries alpha */
};

/* BineDrawSemanticInfo::camera_layout (GcnV2::Plan::CameraLayout). */
enum {
    BINE_CAMERA_NONE = 0,
    BINE_CAMERA_VIEW3X4_PROJECTION4X4 = 1, /* a 3x4 world-to-view matrix and a 4x4 projection */
    BINE_CAMERA_VIEW_PROJECTION4X4 = 2     /* a single 4x4 world-to-clip matrix */
};

typedef struct BineDrawSemanticInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vs_hash;          /* GCN program hashes, as the frame debugger shows them */
    uint64_t ps_hash;
    uint64_t cs_hash;          /* compute programs are not part of a draw: zero in this query */
    uint8_t vs_role;           /* BINE_VS_ROLE_* */
    uint8_t ps_role;           /* BINE_PS_ROLE_* */
    uint8_t camera_layout;     /* BINE_CAMERA_* */
    uint8_t has_bone_palette;  /* 0/1: vertex attributes index a skinning matrix palette */
    uint8_t has_instance_matrix;          /* 0/1: the instance index selects a world matrix */
    uint8_t has_procedural_vertex_offset; /* 0/1: wind/wave/time uniforms move vertices */
    uint8_t reserved[2];                  /* explicit padding (zero) */
    uint32_t num_descriptors;  /* resources of the vertex and pixel module together */
    /* Bit i: the pixel program's sampler in plan slot i (slots 0..31) is only ever used with
     * interpolated surface UVs, i.e. it samples a material texture, not a screen buffer or LUT. */
    uint32_t surface_uv_sampler_mask;
} BineDrawSemanticInfo;

#if defined(__cplusplus)
#define BINE_INSPECTOR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_INSPECTOR_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define BINE_INSPECTOR_CAT_(a, b) a##b
#define BINE_INSPECTOR_CAT(a, b) BINE_INSPECTOR_CAT_(a, b)
#define BINE_INSPECTOR_STATIC_ASSERT(cond, msg) \
    typedef char BINE_INSPECTOR_CAT(bine_inspector_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

BINE_INSPECTOR_STATIC_ASSERT(sizeof(BineDrawSemanticInfo) == 48u,
                             "BineDrawSemanticInfo must be 48 bytes without hidden padding");
BINE_INSPECTOR_STATIC_ASSERT(offsetof(BineDrawSemanticInfo, vs_hash) == 8u,
                             "BineDrawSemanticInfo::vs_hash must be 8-byte aligned");
BINE_INSPECTOR_STATIC_ASSERT(offsetof(BineDrawSemanticInfo, vs_role) == 32u,
                             "BineDrawSemanticInfo::vs_role must be at offset 32");
BINE_INSPECTOR_STATIC_ASSERT(offsetof(BineDrawSemanticInfo, num_descriptors) == 40u,
                             "BineDrawSemanticInfo::num_descriptors must be at offset 40");
BINE_INSPECTOR_STATIC_ASSERT(offsetof(BineDrawSemanticInfo, surface_uv_sampler_mask) == 44u,
                             "BineDrawSemanticInfo::surface_uv_sampler_mask must be at offset 44");

#undef BINE_INSPECTOR_STATIC_ASSERT

/* Fills *out for the pair; 0 (and *out zeroed except struct_size, abi_version and hashes)
 * when the pair is unknown, non-zero when found.  ps_hash may be 0 for a depth-only draw. */
uint32_t BineQueryDrawSemantics(uint64_t vs_hash, uint64_t ps_hash, BineDrawSemanticInfo *out);

/* Writes the badges the frame debugger shows ("[Scene3D] [Camera: VP4x4] [Skinned] ...") into
 * out as a NUL-terminated string (truncated to cap); returns the full length. */
size_t BineFormatDrawBadges(const BineDrawSemanticInfo *info, char *out, size_t cap);

/* Feeds a vec4 to `params[index]` (0..3) of every shader injection, every frame, without
 * touching the mod's manifest: for example the player's position and a trample radius
 * (px, py, pz, radius). Only push constants change, so no pipeline is rebuilt. */
void BineInjectSetParam(uint32_t index, float x, float y, float z, float w);
void BineInjectClearParams(void);

#ifdef __cplusplus
}
#endif

#endif /* BINE_DEV_INSPECTOR_H */

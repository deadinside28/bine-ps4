/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * DEPRECATED / LEGACY COMPATIBILITY HEADER: new plugins and hosts should use
 * <bine/frame_plugin.h> (`BineFramePluginGetVtable`, `BineFramePluginVtable`).
 * This header retains the v1 monolithic contract (`bine_frame_plugin_get_v1`,
 * `bine_frame_contract_t`) for legacy v1 plugins and the layer's internal
 * contract builder while sharing role, channel, and status enums with
 * `frame_plugin.h` so both headers can be included together in any order.
 */
#ifndef BINE_FRAME_PIPELINE_SDK_H
#define BINE_FRAME_PIPELINE_SDK_H

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#include "frame_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BINE_FRAME_PIPELINE_SDK_VERSION 1u
#define BINE_FRAME_PLUGIN_V1_ENTRY_POINT "bine_frame_plugin_get_v1"

/* Which kind of frame the contract describes. */
typedef enum bine_frame_scenario_t {
    BINE_FRAME_SCENARIO_UNKNOWN = 0,
    BINE_FRAME_SCENARIO_GAME_UPSCALER = 1,
    BINE_FRAME_SCENARIO_GAME_TAA = 2,
    BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED = 3,
    BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER = 4
} bine_frame_scenario_t;

/* Quality of one channel or metadata value (values match BineChannelQuality). */
typedef enum bine_channel_quality_t {
    BINE_CHANNEL_MISSING = 0,   /* the resource or parameter does not exist */
    BINE_CHANNEL_ESTIMATED = 1, /* recovered by a layer heuristic or approximation */
    BINE_CHANNEL_EXACT = 2      /* exact data from the game or the translator */
} bine_channel_quality_t;

/* Shared with frame_plugin.h. */
typedef BineFrameRoleBits bine_frame_role_bits_t;
typedef BineFrameChannel bine_frame_channel_t;
typedef BineFrameEvalStatus bine_frame_eval_status_t;

/* Frame flags (bine_frame_contract_t::flags, bit-aligned with BineFrameDispatchFlags). */
typedef uint32_t bine_frame_flags_t;
enum {
    BINE_FRAME_FLAG_NONE = 0u,
    BINE_FRAME_FLAG_REVERSED_Z = 1u << 0,
    BINE_FRAME_FLAG_HDR = 1u << 1,
    BINE_FRAME_FLAG_JITTER_IN_NDC = 1u << 2,
    BINE_FRAME_FLAG_MV_IS_PIXEL_SPACE = 1u << 3,
    BINE_FRAME_FLAG_MV_IS_3D = 1u << 4,
    BINE_FRAME_FLAG_CAMERA_CUT = 1u << 5,
    BINE_FRAME_FLAG_PASS_SKIPPED_NATIVE = 1u << 6,
    BINE_FRAME_FLAG_IN_RENDER_PASS = 1u << 7,
    BINE_FRAME_FLAG_SKINNING_HINT = 1u << 8,
    BINE_FRAME_FLAG_CEL_SHADING_HINT = 1u << 9,
    BINE_FRAME_FLAG_OUTPUT_REGION = 1u << 10,
    BINE_FRAME_FLAG_DUPLICATE_FRAME = 1u << 11,
    BINE_FRAME_FLAG_MV_OBJECT_OVERRIDE = 1u << 12
};
#define BINE_FRAME_CONTRACT_IN_RENDER_PASS BINE_FRAME_FLAG_IN_RENDER_PASS

/* Per-slot flags (bine_frame_image_slot_t::slot_flags). */
enum {
    BINE_FRAME_SLOT_READ = 1u << 0,    /* sampled/input attachment */
    BINE_FRAME_SLOT_WRITE = 1u << 1,   /* storage image / colour attachment */
    BINE_FRAME_SLOT_HISTORY = 1u << 2, /* previous-frame resource */
    BINE_FRAME_SLOT_DEPTH = 1u << 3,   /* depth/stencil format */
    BINE_FRAME_SLOT_HDR = 1u << 4      /* HDR pixel format */
};

/* One image of the legacy v1 contract. */
typedef struct bine_frame_image_slot_t {
    uint32_t struct_size;
    uint32_t abi_version;
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t width;
    uint32_t height;
    VkImageLayout layout_before;
    VkImageLayout layout_after;
    uint32_t quality; /* bine_channel_quality_t */
    uint32_t slot_flags;
    uint32_t reserved;
} bine_frame_image_slot_t;

/* Legacy v1 frame contract. */
typedef struct bine_frame_contract_t {
    uint32_t struct_size;
    uint32_t abi_version;

    /* Frame metadata. */
    uint64_t frame_index;
    uint32_t scenario;    /* bine_frame_scenario_t */
    uint32_t active_role; /* bine_frame_role_bits_t */
    uint32_t target_pass_index;
    uint32_t flags; /* bine_frame_flags_t */
    float dt_seconds;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    float camera_view[16];
    float camera_proj[16];
    float inv_view_proj[16];
    float prev_view_proj[16];
    float jitter_px[2];
    float prev_jitter_px[2];
    float mv_scale[2];
    float near_plane;
    float far_plane;
    float pre_exposure;

    /* Upscaling / anti-aliasing channels. */
    bine_frame_image_slot_t color_unresolved;
    bine_frame_image_slot_t depth;
    bine_frame_image_slot_t motion_vectors;
    bine_frame_image_slot_t exposure;
    bine_frame_image_slot_t reactive_mask;
    bine_frame_image_slot_t transparency_compose_mask;
    bine_frame_image_slot_t history_color;
    bine_frame_image_slot_t output_color;

    /* Frame generation channels. */
    bine_frame_image_slot_t hudless_color;
    bine_frame_image_slot_t ui_overlay;
    bine_frame_image_slot_t optical_flow_hint;
    bine_frame_image_slot_t fg_output;

    /* Denoising channels. */
    bine_frame_image_slot_t diffuse_albedo;
    bine_frame_image_slot_t specular_albedo;
    bine_frame_image_slot_t normals_roughness;
    bine_frame_image_slot_t noisy_diffuse;
    bine_frame_image_slot_t noisy_specular;
    bine_frame_image_slot_t specular_hit_distance;
    bine_frame_image_slot_t diffuse_hit_distance;
    bine_frame_image_slot_t penumbra_shadow;
    bine_frame_image_slot_t noisy_gi;
    bine_frame_image_slot_t denoised_output;

    /* Quality of the scalar/matrix metadata (BINE_FRAME_CHANNEL_METADATA_JITTER/CAMERA). */
    uint32_t jitter_quality; /* bine_channel_quality_t */
    uint32_t camera_quality; /* bine_channel_quality_t */

    /* Append-only v1 tail. */
    uint32_t output_region_x;
    uint32_t output_region_y;
    uint32_t output_region_width;
    uint32_t output_region_height;
} bine_frame_contract_t;

typedef BineFramePluginCaps bine_frame_plugin_caps_t;

#if defined(__cplusplus)
#define BINE_FRAME_SDK_STATIC_ASSERT(condition, message) static_assert(condition, message)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_FRAME_SDK_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#else
#define BINE_FRAME_SDK_CAT_(a, b) a##b
#define BINE_FRAME_SDK_CAT(a, b) BINE_FRAME_SDK_CAT_(a, b)
#define BINE_FRAME_SDK_STATIC_ASSERT(condition, message) \
    typedef char BINE_FRAME_SDK_CAT(bine_frame_sdk_sa_, __LINE__)[(condition) ? 1 : -1]
#endif

BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_image_slot_t, image) == 8u,
                             "image slot: handles must start after the two uint32_t ABI fields");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_image_slot_t, view) == 8u + sizeof(VkImage),
                             "image slot: view must follow image without hidden padding");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_image_slot_t, reserved) ==
                                 offsetof(bine_frame_image_slot_t, slot_flags) + 4u,
                             "image slot: reserved must follow slot_flags");
BINE_FRAME_SDK_STATIC_ASSERT(sizeof(bine_frame_image_slot_t) ==
                                 offsetof(bine_frame_image_slot_t, reserved) + 4u,
                             "image slot: no hidden tail padding");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_plugin_caps_t, required_channels) == 16u,
                             "caps: required_channels must be at 16 on x86-64 and x86-32");
BINE_FRAME_SDK_STATIC_ASSERT(sizeof(bine_frame_plugin_caps_t) == 40u,
                             "caps: stable v1 size on x86-64 and x86-32");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_contract_t, frame_index) == 8u,
                             "contract: frame_index must be 8-byte aligned on both ABIs");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_contract_t, color_unresolved) ==
                                 offsetof(bine_frame_contract_t, pre_exposure) + sizeof(float),
                             "contract: image slots must start right after the metadata");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_contract_t, color_unresolved) == 344u,
                             "contract: metadata layout must be identical on x86-64 and x86-32");
BINE_FRAME_SDK_STATIC_ASSERT(offsetof(bine_frame_contract_t, color_unresolved) % 8u == 0u,
                             "contract: the first image slot must be 8-byte aligned");
#undef BINE_FRAME_SDK_STATIC_ASSERT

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

typedef void (*bine_frame_log_fn_t)(void *user_data, int level, const char *message);

typedef struct bine_frame_host_v1_t {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(VkInstance, instance);
    BINE_PTR_FIELD(VkPhysicalDevice, physical_device);
    BINE_PTR_FIELD(VkDevice, device);
    BINE_PTR_FIELD(VkQueue, queue);
    uint32_t queue_family_index;
    uint32_t reserved;
    BINE_PTR_FIELD(PFN_vkGetInstanceProcAddr, get_instance_proc_addr);
    BINE_PTR_FIELD(PFN_vkGetDeviceProcAddr, get_device_proc_addr);
    BINE_PTR_FIELD(bine_frame_log_fn_t, log_fn);
    BINE_PTR_FIELD(void *, user_data);
    BINE_PTR_FIELD(const char *, upscaler_backend);
    BINE_PTR_FIELD(const char *, upscaler_assets_dir);
} bine_frame_host_v1_t;

#if defined(__cplusplus)
static_assert(sizeof(bine_frame_host_v1_t) == 96u, "bine_frame_host_v1_t must be 96 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(bine_frame_host_v1_t) == 96u, "bine_frame_host_v1_t must be 96 bytes");
#endif

typedef struct bine_frame_plugin_v1_t {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *name;
    uint32_t plugin_version;
    uint32_t reserved;
    VkResult (*query_caps)(bine_frame_plugin_caps_t *out_caps);
    VkResult (*init)(const bine_frame_host_v1_t *host, void **user_ctx);
    void (*shutdown)(void *user_ctx);
    bine_frame_eval_status_t (*evaluate)(void *user_ctx, VkCommandBuffer cmd,
                                         const bine_frame_contract_t *contract);
} bine_frame_plugin_v1_t;

typedef const bine_frame_plugin_v1_t *(*bine_frame_plugin_get_v1_fn_t)(void);

/* --- helpers --------------------------------------------------------------------------------- */

static inline void bine_frame_plugin_caps_init(bine_frame_plugin_caps_t *caps) {
    if (caps == NULL) {
        return;
    }
    bine_frame_zero(caps, sizeof(*caps));
    caps->struct_size = (uint32_t)sizeof(*caps);
    caps->abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
}

static inline size_t bine_frame_channel_offset(bine_frame_channel_t channel) {
    switch (channel) {
    case BINE_FRAME_CHANNEL_COLOR_UNRESOLVED:
        return offsetof(bine_frame_contract_t, color_unresolved);
    case BINE_FRAME_CHANNEL_DEPTH:
        return offsetof(bine_frame_contract_t, depth);
    case BINE_FRAME_CHANNEL_MOTION_VECTORS:
        return offsetof(bine_frame_contract_t, motion_vectors);
    case BINE_FRAME_CHANNEL_EXPOSURE:
        return offsetof(bine_frame_contract_t, exposure);
    case BINE_FRAME_CHANNEL_REACTIVE_MASK:
        return offsetof(bine_frame_contract_t, reactive_mask);
    case BINE_FRAME_CHANNEL_TRANSPARENCY_COMPOSE_MASK:
        return offsetof(bine_frame_contract_t, transparency_compose_mask);
    case BINE_FRAME_CHANNEL_HISTORY_COLOR:
        return offsetof(bine_frame_contract_t, history_color);
    case BINE_FRAME_CHANNEL_OUTPUT_COLOR:
        return offsetof(bine_frame_contract_t, output_color);
    case BINE_FRAME_CHANNEL_HUDLESS_COLOR:
        return offsetof(bine_frame_contract_t, hudless_color);
    case BINE_FRAME_CHANNEL_UI_OVERLAY:
        return offsetof(bine_frame_contract_t, ui_overlay);
    case BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT:
        return offsetof(bine_frame_contract_t, optical_flow_hint);
    case BINE_FRAME_CHANNEL_FG_OUTPUT:
        return offsetof(bine_frame_contract_t, fg_output);
    case BINE_FRAME_CHANNEL_DIFFUSE_ALBEDO:
        return offsetof(bine_frame_contract_t, diffuse_albedo);
    case BINE_FRAME_CHANNEL_SPECULAR_ALBEDO:
        return offsetof(bine_frame_contract_t, specular_albedo);
    case BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS:
        return offsetof(bine_frame_contract_t, normals_roughness);
    case BINE_FRAME_CHANNEL_NOISY_DIFFUSE:
        return offsetof(bine_frame_contract_t, noisy_diffuse);
    case BINE_FRAME_CHANNEL_NOISY_SPECULAR:
        return offsetof(bine_frame_contract_t, noisy_specular);
    case BINE_FRAME_CHANNEL_SPECULAR_HIT_DISTANCE:
        return offsetof(bine_frame_contract_t, specular_hit_distance);
    case BINE_FRAME_CHANNEL_DIFFUSE_HIT_DISTANCE:
        return offsetof(bine_frame_contract_t, diffuse_hit_distance);
    case BINE_FRAME_CHANNEL_PENUMBRA_SHADOW:
        return offsetof(bine_frame_contract_t, penumbra_shadow);
    case BINE_FRAME_CHANNEL_NOISY_GI:
        return offsetof(bine_frame_contract_t, noisy_gi);
    case BINE_FRAME_CHANNEL_DENOISED_OUTPUT:
        return offsetof(bine_frame_contract_t, denoised_output);
    default:
        return (size_t)-1;
    }
}

static inline bine_frame_image_slot_t *bine_frame_contract_channel(bine_frame_contract_t *contract,
                                                                   bine_frame_channel_t channel) {
    const size_t offset = bine_frame_channel_offset(channel);
    if (contract == NULL || offset == (size_t)-1) {
        return NULL;
    }
    return (bine_frame_image_slot_t *)(void *)((unsigned char *)contract + offset);
}

static inline const bine_frame_image_slot_t *bine_frame_contract_channel_const(
    const bine_frame_contract_t *contract, bine_frame_channel_t channel) {
    const size_t offset = bine_frame_channel_offset(channel);
    if (contract == NULL || offset == (size_t)-1) {
        return NULL;
    }
    return (const bine_frame_image_slot_t *)(const void *)((const unsigned char *)contract + offset);
}

static inline int bine_frame_contract_has_channel(const bine_frame_contract_t *contract,
                                                  bine_frame_channel_t channel) {
    const bine_frame_image_slot_t *slot = bine_frame_contract_channel_const(contract, channel);
    return slot != NULL && slot->quality != (uint32_t)BINE_CHANNEL_MISSING &&
           slot->image != VK_NULL_HANDLE && slot->view != VK_NULL_HANDLE;
}

static inline bine_channel_quality_t bine_frame_contract_quality(
    const bine_frame_contract_t *contract, bine_frame_channel_t channel) {
    const bine_frame_image_slot_t *slot;
    if (contract == NULL) {
        return BINE_CHANNEL_MISSING;
    }
    if (channel == BINE_FRAME_CHANNEL_METADATA_JITTER) {
        return (bine_channel_quality_t)contract->jitter_quality;
    }
    if (channel == BINE_FRAME_CHANNEL_METADATA_CAMERA) {
        return (bine_channel_quality_t)contract->camera_quality;
    }
    slot = bine_frame_contract_channel_const(contract, channel);
    return slot != NULL ? (bine_channel_quality_t)slot->quality : BINE_CHANNEL_MISSING;
}

static inline void bine_frame_contract_init(bine_frame_contract_t *contract) {
    uint32_t channel;
    if (contract == NULL) {
        return;
    }
    bine_frame_zero(contract, sizeof(*contract));
    contract->struct_size = (uint32_t)sizeof(*contract);
    contract->abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
    contract->pre_exposure = 1.0f;
    contract->jitter_quality = (uint32_t)BINE_CHANNEL_MISSING;
    contract->camera_quality = (uint32_t)BINE_CHANNEL_MISSING;
    for (channel = 0; channel < (uint32_t)BINE_FRAME_CHANNEL_COUNT; ++channel) {
        bine_frame_image_slot_t *slot =
            bine_frame_contract_channel(contract, (bine_frame_channel_t)channel);
        if (slot == NULL) {
            continue;
        }
        slot->struct_size = (uint32_t)sizeof(*slot);
        slot->abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
        slot->quality = (uint32_t)BINE_CHANNEL_MISSING;
        slot->image = VK_NULL_HANDLE;
        slot->view = VK_NULL_HANDLE;
        slot->format = VK_FORMAT_UNDEFINED;
        slot->layout_before = VK_IMAGE_LAYOUT_UNDEFINED;
        slot->layout_after = VK_IMAGE_LAYOUT_UNDEFINED;
    }
}

static inline int bine_frame_plugin_caps_accept(const bine_frame_plugin_caps_t *caps,
                                                const bine_frame_contract_t *contract) {
    uint32_t channel;
    if (caps == NULL || contract == NULL) {
        return 0;
    }
    if ((caps->roles & contract->active_role) == 0u) {
        return 0;
    }
    if ((caps->required_channels & ~BINE_FRAME_KNOWN_CHANNELS_MASK) != 0u) {
        return 0;
    }
    if (caps->required_channels == 0u) {
        return 1;
    }
    for (channel = 0; channel < (uint32_t)BINE_FRAME_CHANNEL_COUNT; ++channel) {
        bine_channel_quality_t quality;
        if ((caps->required_channels & bine_frame_channel_bit((bine_frame_channel_t)channel)) ==
            0u) {
            continue;
        }
        quality = bine_frame_contract_quality(contract, (bine_frame_channel_t)channel);
        if (quality == BINE_CHANNEL_MISSING) {
            return 0;
        }
        if (quality == BINE_CHANNEL_ESTIMATED && caps->accept_estimated == 0u) {
            return 0;
        }
    }
    return 1;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BINE_FRAME_PIPELINE_SDK_H */

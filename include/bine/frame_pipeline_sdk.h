/* SPDX-FileCopyrightText: Copyright 2026 bbport contributors
 * SPDX-License-Identifier: MIT
 *
 * bine frame pipeline SDK: one C contract between the bine Vulkan layer and an external frame
 * plugin (an upscaler, a denoiser, a frame generator or a temporal accumulator).
 *
 * The layer classifies the passes of a game frame (shader_roles.h), tracks the images, views,
 * attachment bindings and descriptor bindings they use (shader_frames.h) and fills one
 * bine_frame_contract_t per pass. A plugin loaded from BINE_FRAME_PIPELINE_PLUGIN looks at the
 * contract and either records its own commands (the layer suppresses the game's dispatch/draw) or
 * falls back to the native pass. Every channel carries bine_channel_quality_t, so a plugin never
 * has to guess whether a buffer is the game's real depth or a layer estimate.
 *
 * The four entry scenarios (bine_frame_scenario_t):
 *   GAME_UPSCALER          the game has its own upscaler/FG/denoiser; the layer extracts the exact
 *                          images, matrices and jitter from the game's descriptors and passes and
 *                          lets the plugin replace a pass.
 *   GAME_TAA               the game has TAA/temporal accumulation but no full upscaler/denoiser;
 *                          exact channels are used as they are, the rest is estimated or missing.
 *   TRANSLATOR_AUGMENTED   the game runs through a shader/API translator that supplies extra exact
 *                          metadata (camera, jitter, motion hints); missing buffers are estimated.
 *   SYNTHESIZED_LAYER      a legacy renderer (D3D8-11-era, no TAA, no upscaler, no denoiser); the
 *                          layer classifies passes by SPIR-V/attachments and synthesizes the
 *                          contract from what it can observe.
 *
 * This header is pure C11 (gcc -std=c11 -Wall -Wextra -Werror) and C++20, depends only on
 * <stdint.h>, <stddef.h> and <vulkan/vulkan.h>, and ABI-versioned: every exported struct starts
 * with struct_size and abi_version and is extended only by appending fields.
 *
 * Plugin entry point (a shared library):
 *
 *     const bine_frame_plugin_v1_t* bine_frame_plugin_get_v1(void);
 *
 * The layer checks abi_version and struct_size, calls init(host, &user_ctx) once, evaluate() for
 * each pass of an intercepted role and shutdown() at device destruction.
 */
#ifndef BINE_FRAME_PIPELINE_SDK_H
#define BINE_FRAME_PIPELINE_SDK_H

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BINE_FRAME_PIPELINE_SDK_VERSION 1u
#define BINE_FRAME_PLUGIN_ENTRY_POINT "bine_frame_plugin_get_v1"

/* Which kind of frame the contract describes; see the header comment. */
typedef enum bine_frame_scenario_t {
    BINE_FRAME_SCENARIO_UNKNOWN = 0,
    BINE_FRAME_SCENARIO_GAME_UPSCALER = 1,
    BINE_FRAME_SCENARIO_GAME_TAA = 2,
    BINE_FRAME_SCENARIO_TRANSLATOR_AUGMENTED = 3,
    BINE_FRAME_SCENARIO_SYNTHESIZED_LAYER = 4
} bine_frame_scenario_t;

/* Quality of one channel or metadata value. */
typedef enum bine_channel_quality_t {
    BINE_CHANNEL_MISSING = 0,   /* the resource or parameter does not exist */
    BINE_CHANNEL_ESTIMATED = 1, /* recovered by a layer heuristic or approximation */
    BINE_CHANNEL_EXACT = 2      /* exact data from the game or the translator */
} bine_channel_quality_t;

/* Pass roles a plugin may claim (a bitmask; BINE_FRAME_ROLE_NONE for none). */
typedef uint32_t bine_frame_role_bits_t;
enum {
    BINE_FRAME_ROLE_NONE = 0u,
    BINE_FRAME_ROLE_UPSCALER = 1u << 0,
    BINE_FRAME_ROLE_FRAME_GEN = 1u << 1,
    BINE_FRAME_ROLE_DENOISER = 1u << 2,
    BINE_FRAME_ROLE_TAA = 1u << 3
};

/* Frame flags (bine_frame_contract_t::flags). */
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
    /* evaluate() was called from a draw inside an active render pass. The plugin must not record
     * vkCmdDispatch/vkCmdClear*Image/layout transitions there; a compute dispatch outside a pass
     * does not set this flag. */
    BINE_FRAME_FLAG_IN_RENDER_PASS = 1u << 7,
    /* Pass metadata hints from the game profile (`hints=skinning,cel_shading`, or the
     * BINE_UPSCALER_HINTS environment variable). They tell an upscaler that the source contains
     * skinned characters or cel-shading/outline passes whose pixels may change without a reliable
     * motion vector; a reactive mask should protect them. */
    BINE_FRAME_FLAG_SKINNING_HINT = 1u << 8,
    BINE_FRAME_FLAG_CEL_SHADING_HINT = 1u << 9,
    /* The game's composite pass covers only output_region_* of output_color (pillarbox/letterbox
     * on a wider display). Without this flag the region fields are zero and the whole output image
     * is the upscaler's target. */
    BINE_FRAME_FLAG_OUTPUT_REGION = 1u << 10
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

/* A channel: image slots first, then metadata values that have no image (they only report the
 * quality of the scalar/matrix fields). Bit i identifies the channel in the uint64_t masks. */
typedef enum bine_frame_channel_t {
    /* Upscaling / anti-aliasing. */
    BINE_FRAME_CHANNEL_COLOR_UNRESOLVED = 0,
    BINE_FRAME_CHANNEL_DEPTH = 1,
    BINE_FRAME_CHANNEL_MOTION_VECTORS = 2,
    BINE_FRAME_CHANNEL_EXPOSURE = 3,
    BINE_FRAME_CHANNEL_REACTIVE_MASK = 4,
    BINE_FRAME_CHANNEL_TRANSPARENCY_COMPOSE_MASK = 5,
    BINE_FRAME_CHANNEL_HISTORY_COLOR = 6,
    BINE_FRAME_CHANNEL_OUTPUT_COLOR = 7,
    /* Frame generation. */
    BINE_FRAME_CHANNEL_HUDLESS_COLOR = 8,
    BINE_FRAME_CHANNEL_UI_OVERLAY = 9,
    BINE_FRAME_CHANNEL_OPTICAL_FLOW_HINT = 10,
    BINE_FRAME_CHANNEL_FG_OUTPUT = 11,
    /* Denoising (DLSS-RR / NRD / SVGF-shaped inputs and outputs). */
    BINE_FRAME_CHANNEL_DIFFUSE_ALBEDO = 12,
    BINE_FRAME_CHANNEL_SPECULAR_ALBEDO = 13,
    BINE_FRAME_CHANNEL_NORMALS_ROUGHNESS = 14,
    BINE_FRAME_CHANNEL_NOISY_DIFFUSE = 15,
    BINE_FRAME_CHANNEL_NOISY_SPECULAR = 16,
    BINE_FRAME_CHANNEL_SPECULAR_HIT_DISTANCE = 17,
    BINE_FRAME_CHANNEL_DIFFUSE_HIT_DISTANCE = 18,
    BINE_FRAME_CHANNEL_PENUMBRA_SHADOW = 19,
    BINE_FRAME_CHANNEL_NOISY_GI = 20,
    BINE_FRAME_CHANNEL_DENOISED_OUTPUT = 21,
    /* Metadata channels: quality of bine_frame_contract_t fields, not an image. */
    BINE_FRAME_CHANNEL_METADATA_JITTER = 22,
    BINE_FRAME_CHANNEL_METADATA_CAMERA = 23,
    BINE_FRAME_CHANNEL_COUNT = 24
} bine_frame_channel_t;

#define BINE_FRAME_CHANNEL_IMAGE_COUNT 22

/* One image of the contract: the game's resource plus where it is and how exact it is. The enum
 * values are stored as uint32_t: the size of an enum is compiler-dependent (-fshort-enums), an ABI
 * struct must not be. The explicit `reserved` tail gives the slot a deterministic size (no hidden
 * tail padding) and reserves room for one future uint32_t field without changing struct_size. */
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

/* One frame pass as the plugin sees it. Appended fields are allowed in a later SDK version; the
 * layer always passes its own struct_size. The scenario/role/quality fields are uint32_t (not
 * enum) so x86-64 and x86-32 compilers agree on offsets and sizes. */
typedef struct bine_frame_contract_t {
    uint32_t struct_size;
    uint32_t abi_version;

    /* Frame metadata. */
    uint64_t frame_index;
    uint32_t scenario;     /* bine_frame_scenario_t */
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

    /* Append-only v1 tail: the display region (in output_color pixels) the game's composite pass
     * actually covers. `output_region_width == 0` means "the whole output image". A pillarboxed
     * 16:9 scene inside a 21:9 frame sets x = (display_width - width) / 2. */
    uint32_t output_region_x;
    uint32_t output_region_y;
    uint32_t output_region_width;
    uint32_t output_region_height;
} bine_frame_contract_t;

/* What a plugin declares before it sees a frame. On query_caps the host passes this struct with
 * struct_size = sizeof(bine_frame_plugin_caps_t) as the buffer capacity and abi_version = the SDK
 * version it speaks; the plugin must not write past struct_size and reports back the size it
 * filled (>= BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE, <= the input capacity). caps_flags is explicit
 * padding/reserved space: it keeps required_channels (uint64_t) at offset 16 on both x86-64 and
 * x86-32 instead of leaving a compiler-dependent hole after roles. */
typedef struct bine_frame_plugin_caps_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t roles; /* bine_frame_role_bits_t */
    uint32_t caps_flags; /* reserved for future capability bits; 0 in v1 */
    uint64_t required_channels; /* bine_frame_channel_t bits that must not be MISSING */
    uint64_t desired_channels;  /* nice to have; a missing one does not force a fallback */
    uint32_t accept_estimated; /* nonzero: ESTIMATED satisfies a required channel */
    uint32_t reserved;
} bine_frame_plugin_caps_t;

/* The smallest caps prefix a v1 host can use: everything except the reserved tail. */
#define BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE ((uint32_t)offsetof(bine_frame_plugin_caps_t, reserved))
/* Every channel bit the v1 host understands. A plugin requiring any other bit (a newer SDK
 * channel) cannot be satisfied by this host. */
#define BINE_FRAME_KNOWN_CHANNELS_MASK \
    ((((uint64_t)1u) << (uint32_t)BINE_FRAME_CHANNEL_COUNT) - (uint64_t)1u)

/* The ABI must be layout-stable: no behind-the-scenes padding, no compiler-sized enums. */
#if defined(__cplusplus)
#define BINE_FRAME_STATIC_ASSERT(condition, message) static_assert(condition, message)
#else
#define BINE_FRAME_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#endif
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_image_slot_t, image) == 8u,
                         "image slot: handles must start after the two uint32_t ABI fields");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_image_slot_t, view) == 8u + sizeof(VkImage),
                         "image slot: view must follow image without hidden padding");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_image_slot_t, reserved) ==
                             offsetof(bine_frame_image_slot_t, slot_flags) + 4u,
                         "image slot: reserved must follow slot_flags");
BINE_FRAME_STATIC_ASSERT(sizeof(bine_frame_image_slot_t) ==
                             offsetof(bine_frame_image_slot_t, reserved) + 4u,
                         "image slot: no hidden tail padding");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_plugin_caps_t, required_channels) == 16u,
                         "caps: required_channels must be at 16 on x86-64 and x86-32");
BINE_FRAME_STATIC_ASSERT(sizeof(bine_frame_plugin_caps_t) == 40u,
                         "caps: stable v1 size on x86-64 and x86-32");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_contract_t, frame_index) == 8u,
                         "contract: frame_index must be 8-byte aligned on both ABIs");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_contract_t, color_unresolved) ==
                             offsetof(bine_frame_contract_t, pre_exposure) + sizeof(float),
                         "contract: image slots must start right after the metadata");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_contract_t, color_unresolved) == 344u,
                         "contract: metadata layout must be identical on x86-64 and x86-32");
BINE_FRAME_STATIC_ASSERT(offsetof(bine_frame_contract_t, color_unresolved) % 8u == 0u,
                         "contract: the first image slot must be 8-byte aligned");
#undef BINE_FRAME_STATIC_ASSERT

typedef enum bine_frame_eval_status_t {
    BINE_FRAME_EVAL_ERROR = 0,           /* plugin failed: the layer runs the native pass */
    BINE_FRAME_EVAL_EXECUTED = 1,        /* plugin recorded its own commands into cmd (in observe
                                          * mode the layer cannot undo them, so record nothing) */
    BINE_FRAME_EVAL_FALLBACK_NATIVE = 2  /* plugin declined: the layer must run the native pass */
} bine_frame_eval_status_t;

typedef void (*bine_frame_log_fn_t)(void* user_data, int level, const char* message);

/* Device information and dispatch entry points handed to a plugin once. The proc-addr pointers are
 * resolved below the bine layer (the next layer or the driver), so a plugin calling them cannot
 * re-enter the interception wrapper. */
typedef struct bine_frame_host_v1_t {
    uint32_t struct_size;
    uint32_t abi_version;
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family_index;
    uint32_t reserved;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr;
    bine_frame_log_fn_t log_fn;
    void* user_data;
    /* Resolved profile settings for an upscaler plugin, appended in v1: the host fills them from
     * BINE_UPSCALER_BACKEND/`upscaler_backend` and BINE_FSR4_ASSETS_DIR/`fsr4_assets_dir`.
     * A plugin must check struct_size before reading them; an older host stops at user_data. */
    const char* upscaler_backend;
    const char* upscaler_assets_dir;
} bine_frame_host_v1_t;

/* The exported plugin interface. */
typedef struct bine_frame_plugin_v1_t {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* name;
    uint32_t plugin_version;
    uint32_t reserved;
    VkResult (*query_caps)(bine_frame_plugin_caps_t* out_caps);
    VkResult (*init)(const bine_frame_host_v1_t* host, void** user_ctx);
    void (*shutdown)(void* user_ctx);
    bine_frame_eval_status_t (*evaluate)(void* user_ctx, VkCommandBuffer cmd,
                                         const bine_frame_contract_t* contract);
} bine_frame_plugin_v1_t;

typedef const bine_frame_plugin_v1_t* (*bine_frame_plugin_get_v1_fn_t)(void);

/* --- helpers --------------------------------------------------------------------------------- */

/* Zero-filled copy without <string.h> (the header is C11 with three includes only) and without
 * an aggregate initializer, which -Wextra reports as missing field initializers. */
static inline void bine_frame_zero(void* memory, size_t size) {
    unsigned char* bytes = (unsigned char*)memory;
    size_t index;
    for (index = 0; index < size; ++index) {
        bytes[index] = 0;
    }
}

static inline void bine_frame_plugin_caps_init(bine_frame_plugin_caps_t* caps) {
    if (caps == NULL) {
        return;
    }
    /* Zero the whole object, padding included: struct assignment may leave padding bytes
     * unspecified, and the caps struct crosses the plugin boundary. */
    bine_frame_zero(caps, sizeof(*caps));
    caps->struct_size = (uint32_t)sizeof(*caps);
    caps->abi_version = BINE_FRAME_PIPELINE_SDK_VERSION;
}

/* The byte offset of an image channel's slot in the contract, (size_t)-1 for a metadata channel or
 * an out-of-range value. One table instead of two switch bodies keeps the const and non-const
 * accessors free of const casts. */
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
        return (size_t)-1; /* metadata channels have no image slot */
    }
}

/* The slot of an image channel, NULL for a metadata channel or an out-of-range value. */
static inline bine_frame_image_slot_t* bine_frame_contract_channel(bine_frame_contract_t* contract,
                                                                  bine_frame_channel_t channel) {
    const size_t offset = bine_frame_channel_offset(channel);
    if (contract == NULL || offset == (size_t)-1) {
        return NULL;
    }
    return (bine_frame_image_slot_t*)(void*)((unsigned char*)contract + offset);
}

static inline const bine_frame_image_slot_t* bine_frame_contract_channel_const(
    const bine_frame_contract_t* contract, bine_frame_channel_t channel) {
    const size_t offset = bine_frame_channel_offset(channel);
    if (contract == NULL || offset == (size_t)-1) {
        return NULL;
    }
    return (const bine_frame_image_slot_t*)(const void*)((const unsigned char*)contract + offset);
}

/* Whether the channel carries a usable image: present, not MISSING, with both handles. */
static inline int bine_frame_contract_has_channel(const bine_frame_contract_t* contract,
                                                  bine_frame_channel_t channel) {
    const bine_frame_image_slot_t* slot = bine_frame_contract_channel_const(contract, channel);
    return slot != NULL && slot->quality != (uint32_t)BINE_CHANNEL_MISSING &&
           slot->image != VK_NULL_HANDLE && slot->view != VK_NULL_HANDLE;
}

static inline uint64_t bine_frame_channel_bit(bine_frame_channel_t channel) {
    if ((uint32_t)channel >= 64u) {
        return 0u; /* no channel index maps to a bit of the 64-bit masks */
    }
    return (uint64_t)1u << (uint32_t)channel;
}

/* Quality of a contract field or channel without an image slot. */
static inline bine_channel_quality_t bine_frame_contract_quality(
    const bine_frame_contract_t* contract, bine_frame_channel_t channel) {
    const bine_frame_image_slot_t* slot;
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

/* Zero a contract, stamp the ABI of this build into it and mark every slot MISSING. */
static inline void bine_frame_contract_init(bine_frame_contract_t* contract) {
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
        bine_frame_image_slot_t* slot =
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

/* The base requirements a plugin's caps put on a contract: at least one claimed role is active and
 * every required channel is present with a quality the plugin accepts. A channel bit this SDK does
 * not know (>= BINE_FRAME_CHANNEL_COUNT) cannot be satisfied, so such caps are rejected. */
static inline int bine_frame_plugin_caps_accept(const bine_frame_plugin_caps_t* caps,
                                                const bine_frame_contract_t* contract) {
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

/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: Unified C99 Frame Plugin ABI (`include/bine/frame_plugin.h`).
 *
 * This header defines the permissive (0BSD), self-contained C99 ABI between the
 * universal Vulkan frame layer (`VkLayer_bine_shader_mods`) or the bine core
 * renderer and external frame plugins across three roles:
 *   1. Upscaler       (BINE_FRAME_ROLE_UPSCALER)
 *   2. RT Denoiser    (BINE_FRAME_ROLE_RT_DENOISER)
 *   3. Frame Gen      (BINE_FRAME_ROLE_FRAME_GEN)
 *
 * It depends only on <stdint.h> and <stddef.h> (plus optional <vulkan/vulkan.h>
 * when already included or when BINE_FRAME_PLUGIN_INCLUDE_VULKAN is defined),
 * with zero C++ or internal bine headers.
 *
 * All ABI structs are POD, start with `struct_size` and `abi_version`, store
 * enum/bitmask values in fixed-width uint32_t fields, and grow append-only.
 */
#ifndef BINE_FRAME_PLUGIN_H
#define BINE_FRAME_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#if defined(BINE_FRAME_PLUGIN_INCLUDE_VULKAN) && !defined(VK_VERSION_1_0) && !defined(VULKAN_H_)
#include <vulkan/vulkan.h>
#endif

#if !defined(VK_VERSION_1_0) && !defined(VULKAN_H_)
/* Forward declarations for standalone C99 compilation without <vulkan/vulkan.h>. */
typedef struct VkInstance_T *BineVkInstance;
typedef struct VkPhysicalDevice_T *BineVkPhysicalDevice;
typedef struct VkDevice_T *BineVkDevice;
typedef struct VkQueue_T *BineVkQueue;
typedef struct VkCommandBuffer_T *BineVkCommandBuffer;
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || \
    defined(__aarch64__)
typedef struct VkImage_T *BineVkImage;
typedef struct VkImageView_T *BineVkImageView;
#else
typedef uint64_t BineVkImage;
typedef uint64_t BineVkImageView;
#endif
typedef void (*BineVkVoidFunction)(void);
typedef BineVkVoidFunction (*BinePFN_vkGetInstanceProcAddr)(BineVkInstance instance,
                                                            const char *pName);
typedef BineVkVoidFunction (*BinePFN_vkGetDeviceProcAddr)(BineVkDevice device,
                                                          const char *pName);
#else
typedef VkInstance BineVkInstance;
typedef VkPhysicalDevice BineVkPhysicalDevice;
typedef VkDevice BineVkDevice;
typedef VkQueue BineVkQueue;
typedef VkCommandBuffer BineVkCommandBuffer;
typedef VkImage BineVkImage;
typedef VkImageView BineVkImageView;
typedef PFN_vkGetInstanceProcAddr BinePFN_vkGetInstanceProcAddr;
typedef PFN_vkGetDeviceProcAddr BinePFN_vkGetDeviceProcAddr;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BINE_FRAME_PLUGIN_ABI_VERSION 1u
#define BINE_FRAME_PLUGIN_ENTRY_POINT "BineFramePluginGetVtable"

/* Plugin role bitmask (BineFramePluginCaps::roles). */
typedef uint32_t BineFrameRoleBits;
enum {
    BINE_FRAME_ROLE_NONE        = 0u,
    BINE_FRAME_ROLE_UPSCALER    = 1u << 0,
    BINE_FRAME_ROLE_RT_DENOISER = 1u << 1,
    BINE_FRAME_ROLE_FRAME_GEN   = 1u << 2,
    BINE_FRAME_ROLE_TAA         = 1u << 3
};

/* Four input-data scenarios detected by VkLayer_bine_shader_mods. */
typedef enum BineFrameInputTier {
    BINE_INPUT_TIER_UNKNOWN = 0,
    /* 1. Native upscaler present: colour + depth + MV + jitter + reactive. */
    BINE_INPUT_TIER_NATIVE_UPSCALER = 1,
    /* 2. Native TAA present: colour + depth + MV + jitter (no upscaler). */
    BINE_INPUT_TIER_TAA_REPLACE = 2,
    /* 3. Partial data: colour + depth without MV or jitter -> layer/plugin
     *    synthesizes camera_mv + viewport jitter. */
    BINE_INPUT_TIER_PARTIAL_SYNTH = 3,
    /* 4. No temporal/upscale data: pure render -> drs_viewport /
     *    swapchain_upscale + fail-safe frame verdict veto. */
    BINE_INPUT_TIER_SYNTHESIZED_DRS = 4
} BineFrameInputTier;

/* Per-channel provenance / quality reported by the layer. */
typedef enum BineChannelQuality {
    BINE_CHANNEL_QUALITY_MISSING   = 0,
    BINE_CHANNEL_QUALITY_ESTIMATED = 1,
    BINE_CHANNEL_QUALITY_EXACT     = 2
} BineChannelQuality;

/* Common dispatch flags (upscaler, denoiser, frame gen). */
typedef uint32_t BineFrameDispatchFlags;
enum {
    BINE_FRAME_DISPATCH_NONE              = 0u,
    BINE_FRAME_DISPATCH_REVERSED_Z        = 1u << 0,
    BINE_FRAME_DISPATCH_HDR               = 1u << 1,
    BINE_FRAME_DISPATCH_JITTER_IN_NDC     = 1u << 2,
    BINE_FRAME_DISPATCH_MV_PIXEL_SPACE    = 1u << 3,
    BINE_FRAME_DISPATCH_MV_IS_3D          = 1u << 4,
    BINE_FRAME_DISPATCH_CAMERA_CUT        = 1u << 5,
    BINE_FRAME_DISPATCH_IN_RENDER_PASS    = 1u << 6,
    BINE_FRAME_DISPATCH_SKINNING_HINT     = 1u << 7,
    BINE_FRAME_DISPATCH_CEL_SHADING_HINT  = 1u << 8,
    BINE_FRAME_DISPATCH_OUTPUT_REGION     = 1u << 9
};

/* Per-image slot flags (BineFrameImage::slot_flags). */
enum {
    BINE_FRAME_IMAGE_READ    = 1u << 0,
    BINE_FRAME_IMAGE_WRITE   = 1u << 1,
    BINE_FRAME_IMAGE_HISTORY = 1u << 2,
    BINE_FRAME_IMAGE_DEPTH   = 1u << 3,
    BINE_FRAME_IMAGE_HDR     = 1u << 4
};

/* RT denoiser signal classification. */
typedef enum BineRtSignalKind {
    BINE_RT_SIGNAL_DIFFUSE  = 0,
    BINE_RT_SIGNAL_SPECULAR = 1,
    BINE_RT_SIGNAL_SHADOW   = 2,
    BINE_RT_SIGNAL_AO       = 3,
    BINE_RT_SIGNAL_GI       = 4
} BineRtSignalKind;

/* Return status of dispatch_* callbacks. */
typedef enum BineFrameEvalStatus {
    BINE_FRAME_EVAL_ERROR           = 0,
    BINE_FRAME_EVAL_EXECUTED        = 1,
    BINE_FRAME_EVAL_FALLBACK_NATIVE = 2
} BineFrameEvalStatus;

/* POD image descriptor shared across all three plugin roles. */
typedef struct BineFrameImage {
    uint32_t struct_size;
    uint32_t abi_version;
    BineVkImage image;
    BineVkImageView view;
    uint32_t format;        /* VkFormat */
    uint32_t width;
    uint32_t height;
    uint32_t layout_before; /* VkImageLayout */
    uint32_t layout_after;  /* VkImageLayout */
    uint32_t quality;       /* BineChannelQuality */
    uint32_t slot_flags;    /* BINE_FRAME_IMAGE_* */
    uint32_t reserved;
} BineFrameImage;

/* --- 1. Upscaler ---------------------------------------------------------- */

typedef struct BineUpscalerInputs {
    BineFrameImage colour;
    BineFrameImage depth;
    BineFrameImage motion_vectors;
    BineFrameImage reactive_mask;
    BineFrameImage exposure;
    float jitter_x;
    float jitter_y;
    float prev_jitter_x;
    float prev_jitter_y;
    float mv_scale_x;
    float mv_scale_y;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    float sharpness;
    uint32_t reset;
    uint32_t flags; /* BineFrameDispatchFlags */
} BineUpscalerInputs;

typedef struct BineUpscalerDispatchDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineVkCommandBuffer command_buffer;
    uint32_t tier; /* BineFrameInputTier */
    uint32_t reserved;
    uint64_t frame_index;
    float dt_seconds;
    float pre_exposure;
    float near_plane;
    float far_plane;
    BineUpscalerInputs inputs;
    BineFrameImage output_colour;
    uint32_t output_region_x;
    uint32_t output_region_y;
    uint32_t output_region_width;
    uint32_t output_region_height;
} BineUpscalerDispatchDesc;

/* --- 2. RT Denoiser ------------------------------------------------------- */

typedef struct BineRtDenoiserInputs {
    BineFrameImage noisy_signal;
    BineFrameImage guide_albedo;
    BineFrameImage guide_specular_albedo;
    BineFrameImage guide_normal_roughness;
    BineFrameImage depth;
    BineFrameImage motion_vectors;
    BineFrameImage hit_distance;
    uint32_t signal_kind; /* BineRtSignalKind */
    uint32_t width;
    uint32_t height;
    uint32_t reset;
    float jitter_x;
    float jitter_y;
    uint32_t flags; /* BineFrameDispatchFlags */
    uint32_t reserved;
} BineRtDenoiserInputs;

typedef struct BineRtDenoiserDispatchDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineVkCommandBuffer command_buffer;
    uint32_t tier; /* BineFrameInputTier */
    uint32_t reserved;
    uint64_t frame_index;
    float dt_seconds;
    float near_plane;
    float far_plane;
    float reserved_f;
    BineRtDenoiserInputs inputs;
    BineFrameImage denoised_out;
} BineRtDenoiserDispatchDesc;

/* --- 3. Frame Generation -------------------------------------------------- */

typedef struct BineFrameGenInputs {
    BineFrameImage curr_colour;
    BineFrameImage prev_colour;
    BineFrameImage depth;
    BineFrameImage motion_vectors;
    BineFrameImage hudless_colour;
    BineFrameImage ui_overlay;
    BineFrameImage optical_flow_hint;
    uint32_t width;
    uint32_t height;
    uint32_t optical_flow_enabled;
    uint32_t reset;
    uint64_t frame_index;
    float dt_seconds;
    uint32_t flags; /* BineFrameDispatchFlags */
} BineFrameGenInputs;

typedef struct BineFrameGenDispatchDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineVkCommandBuffer command_buffer;
    uint32_t tier; /* BineFrameInputTier */
    uint32_t reserved;
    BineFrameGenInputs inputs;
    BineFrameImage output_colour;
    float interpolated_t;
    uint32_t reserved_tail;
} BineFrameGenDispatchDesc;

/* --- Plugin capabilities, host info & vtable ------------------------------ */

typedef struct BineFramePluginCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t roles;                /* BineFrameRoleBits */
    uint32_t supported_tiers_mask; /* bit i = (1u << BineFrameInputTier) */
    uint32_t accept_estimated;     /* non-zero: ESTIMATED channels accepted */
    uint32_t reserved;
} BineFramePluginCaps;

typedef void (*BineFrameLogFn)(void *user_data, int level, const char *message);

typedef struct BineFrameHostInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    BineVkInstance instance;
    BineVkPhysicalDevice physical_device;
    BineVkDevice device;
    BineVkQueue queue;
    uint32_t queue_family_index;
    uint32_t reserved;
    BinePFN_vkGetInstanceProcAddr get_instance_proc_addr;
    BinePFN_vkGetDeviceProcAddr get_device_proc_addr;
    BineFrameLogFn log_fn;
    void *user_data;
    const char *upscaler_backend;
    const char *upscaler_assets_dir;
} BineFrameHostInfo;

typedef struct BineFramePluginVtable {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *name;
    uint32_t plugin_version;
    uint32_t reserved;
    int32_t (*init)(const BineFrameHostInfo *host, void **out_user_ctx);
    void (*shutdown)(void *user_ctx);
    int32_t (*query_caps)(BineFramePluginCaps *out_caps);
    BineFrameEvalStatus (*dispatch_upscaler)(void *user_ctx,
                                             const BineUpscalerDispatchDesc *desc);
    BineFrameEvalStatus (*dispatch_denoiser)(void *user_ctx,
                                             const BineRtDenoiserDispatchDesc *desc);
    BineFrameEvalStatus (*dispatch_frame_gen)(void *user_ctx,
                                              const BineFrameGenDispatchDesc *desc);
} BineFramePluginVtable;

typedef const BineFramePluginVtable *(*BineFramePluginGetVtableFn)(void);

/* Exported symbol implemented by every frame plugin shared library. */
const BineFramePluginVtable *BineFramePluginGetVtable(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BINE_FRAME_PLUGIN_H */

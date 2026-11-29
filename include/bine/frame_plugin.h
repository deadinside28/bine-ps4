/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: Unified C99 Frame Plugin ABI (`include/bine/frame_plugin.h`).
 *
 * This header defines the permissive (0BSD), self-contained C99 ABI between the
 * universal Vulkan frame layer (`VkLayer_bine_shader_mods`) or the bine core
 * renderer and external frame plugins across three roles:
 *   1. Upscaler       (BINE_FRAME_ROLE_UPSCALER)
 *   2. Frame Gen      (BINE_FRAME_ROLE_FRAME_GEN)
 *   3. RT Denoiser    (BINE_FRAME_ROLE_RT_DENOISER)
 *   (plus TAA replacement via BINE_FRAME_ROLE_TAA)
 *
 * It depends only on <stdint.h> and <stddef.h> (plus optional <vulkan/vulkan.h>
 * when already included or when BINE_FRAME_PLUGIN_INCLUDE_VULKAN is defined),
 * with zero C++ or internal bine headers.
 *
 * All ABI structs are POD, start with `struct_size` and `abi_version`, store
 * enum/bitmask values in fixed-width uint32_t fields, pad pointer/handle slots
 * to identical 8-byte boundaries on 32-bit and 64-bit targets (Linux i386,
 * Windows x86, x86-64), and grow append-only.
 *
 * Host loading: set `BINE_FRAME_PIPELINE_PLUGIN=/path/to/plugin.so` (or the
 * `plugin=/path/to/plugin.so` profile key) to load an external frame plugin
 * via `BineFramePluginGetVtable`. Define `BINE_FRAME_PLUGIN_IMPLEMENTATION`
 * before including this header in a plugin to mark `BineFramePluginGetVtable`
 * with `BINE_FRAME_PLUGIN_EXPORT`.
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
    defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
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

/* Cross-platform symbol export macro for the plugin entry point. */
#if defined(_WIN32)
#define BINE_FRAME_PLUGIN_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define BINE_FRAME_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define BINE_FRAME_PLUGIN_EXPORT
#endif

/* Guarantees identical 8-byte slots and field offsets on 64-bit and 32-bit
 * (both Linux i386 and Windows x86) targets for dispatchable handles and pointers. */
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || \
    defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define BINE_FRAME_PTR_FIELD(type, name) type name
#else
#define BINE_FRAME_PTR_FIELD(type, name) \
    type name; \
    uint32_t name##_pad32_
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
    BINE_FRAME_ROLE_FRAME_GEN   = 1u << 1,
    BINE_FRAME_ROLE_RT_DENOISER = 1u << 2,
    BINE_FRAME_ROLE_DENOISER    = 1u << 2,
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
    BINE_FRAME_DISPATCH_NONE                = 0u,
    BINE_FRAME_DISPATCH_REVERSED_Z          = 1u << 0,
    BINE_FRAME_DISPATCH_HDR                 = 1u << 1,
    BINE_FRAME_DISPATCH_JITTER_IN_NDC       = 1u << 2,
    BINE_FRAME_DISPATCH_MV_PIXEL_SPACE      = 1u << 3,
    BINE_FRAME_DISPATCH_MV_IS_3D            = 1u << 4,
    BINE_FRAME_DISPATCH_CAMERA_CUT          = 1u << 5,
    BINE_FRAME_DISPATCH_PASS_SKIPPED_NATIVE = 1u << 6,
    /* Dispatched inside an active render pass; compute/layout transitions are forbidden. */
    BINE_FRAME_DISPATCH_IN_RENDER_PASS      = 1u << 7,
    BINE_FRAME_DISPATCH_SKINNING_HINT       = 1u << 8,
    BINE_FRAME_DISPATCH_CEL_SHADING_HINT    = 1u << 9,
    BINE_FRAME_DISPATCH_OUTPUT_REGION       = 1u << 10,
    BINE_FRAME_DISPATCH_DUPLICATE_FRAME     = 1u << 11,
    BINE_FRAME_DISPATCH_MV_OBJECT_OVERRIDE  = 1u << 12
};

/* Per-image slot flags (BineFrameImage::slot_flags). */
enum {
    BINE_FRAME_IMAGE_READ    = 1u << 0,
    BINE_FRAME_IMAGE_WRITE   = 1u << 1,
    BINE_FRAME_IMAGE_HISTORY = 1u << 2,
    BINE_FRAME_IMAGE_DEPTH   = 1u << 3,
    BINE_FRAME_IMAGE_HDR     = 1u << 4
};

/* Channel identifiers for required_channels / desired_channels capability bitmasks. */
typedef enum BineFrameChannel {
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
    /* Denoising. */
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
    /* Metadata channels (no image slot). */
    BINE_FRAME_CHANNEL_METADATA_JITTER = 22,
    BINE_FRAME_CHANNEL_METADATA_CAMERA = 23,
    BINE_FRAME_CHANNEL_COUNT = 24
} BineFrameChannel;

#define BINE_FRAME_CHANNEL_IMAGE_COUNT 22
#define BINE_FRAME_KNOWN_CHANNELS_MASK \
    ((((uint64_t)1u) << (uint32_t)BINE_FRAME_CHANNEL_COUNT) - (uint64_t)1u)

/* RT denoiser signal classification. */
typedef enum BineRtSignalKind {
    BINE_RT_SIGNAL_DIFFUSE  = 0,
    BINE_RT_SIGNAL_SPECULAR = 1,
    BINE_RT_SIGNAL_SHADOW   = 2,
    BINE_RT_SIGNAL_AO       = 3,
    BINE_RT_SIGNAL_GI       = 4
} BineRtSignalKind;

/* Return status of dispatch_* callbacks (aligned with bine_upscaler_result_t). */
typedef enum BineFrameEvalStatus {
    BINE_FRAME_EVAL_EXECUTED        = 0,
    BINE_FRAME_EVAL_FALLBACK_NATIVE = 1,
    BINE_FRAME_EVAL_ERROR           = 2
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
    uint32_t struct_size;
    uint32_t abi_version;
    BineFrameImage colour;
    BineFrameImage depth;
    BineFrameImage motion_vectors;
    BineFrameImage reactive_mask;
    BineFrameImage exposure;
    BineFrameImage history_colour;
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
    uint32_t flags;          /* BineFrameDispatchFlags */
    uint32_t jitter_quality; /* BineChannelQuality */
    uint32_t camera_quality; /* BineChannelQuality */
    uint32_t reserved;
    float camera_view[16];
    float camera_proj[16];
    float inv_view_proj[16];
    float prev_view_proj[16];
} BineUpscalerInputs;

typedef struct BineUpscalerDispatchDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_FRAME_PTR_FIELD(BineVkCommandBuffer, command_buffer);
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
    /* Append-only: optional R8/R16 transparency-and-composition mask. */
    BineFrameImage transparency_compose_mask;
} BineUpscalerDispatchDesc;

/* --- 2. RT Denoiser ------------------------------------------------------- */

typedef struct BineRtDenoiserInputs {
    uint32_t struct_size;
    uint32_t abi_version;
    BineFrameImage noisy_signal;
    BineFrameImage noisy_specular;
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
    float mv_scale_x;
    float mv_scale_y;
    uint32_t flags; /* BineFrameDispatchFlags */
    uint32_t reserved;
} BineRtDenoiserInputs;

typedef struct BineRtDenoiserDispatchDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_FRAME_PTR_FIELD(BineVkCommandBuffer, command_buffer);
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
    uint32_t struct_size;
    uint32_t abi_version;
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
    float mv_scale_x;
    float mv_scale_y;
    uint32_t reserved0;
    uint32_t reserved1;
} BineFrameGenInputs;

typedef struct BineFrameGenDispatchDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_FRAME_PTR_FIELD(BineVkCommandBuffer, command_buffer);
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
    uint64_t required_channels;    /* BineFrameChannel bitmask that must not be MISSING */
    uint64_t desired_channels;     /* nice to have; missing does not force fallback */
    uint32_t accept_estimated;     /* non-zero: ESTIMATED channels accepted */
    uint32_t reserved;
} BineFramePluginCaps;

#define BINE_FRAME_PLUGIN_CAPS_MIN_V1_SIZE ((uint32_t)offsetof(BineFramePluginCaps, reserved))

typedef void (*BineFrameLogFn)(void *user_data, int level, const char *message);

typedef struct BineFrameHostInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_FRAME_PTR_FIELD(BineVkInstance, instance);
    BINE_FRAME_PTR_FIELD(BineVkPhysicalDevice, physical_device);
    BINE_FRAME_PTR_FIELD(BineVkDevice, device);
    BINE_FRAME_PTR_FIELD(BineVkQueue, queue);
    uint32_t queue_family_index;
    uint32_t reserved;
    BINE_FRAME_PTR_FIELD(BinePFN_vkGetInstanceProcAddr, get_instance_proc_addr);
    BINE_FRAME_PTR_FIELD(BinePFN_vkGetDeviceProcAddr, get_device_proc_addr);
    BINE_FRAME_PTR_FIELD(BineFrameLogFn, log_fn);
    BINE_FRAME_PTR_FIELD(void *, user_data);
    BINE_FRAME_PTR_FIELD(const char *, upscaler_backend);
    BINE_FRAME_PTR_FIELD(const char *, upscaler_assets_dir);
} BineFrameHostInfo;

typedef struct BineFramePluginVkExtensions {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t instance_extension_count; /* in: capacity of instance_extensions; out: required count */
    uint32_t device_extension_count;   /* in: capacity of device_extensions; out: required count */
    BINE_FRAME_PTR_FIELD(const char **, instance_extensions);
    BINE_FRAME_PTR_FIELD(const char **, device_extensions);
} BineFramePluginVkExtensions;

typedef int32_t (*BineFramePluginInitFn)(const BineFrameHostInfo *host, void **out_user_ctx);
typedef void (*BineFramePluginShutdownFn)(void *user_ctx);
typedef int32_t (*BineFramePluginQueryCapsFn)(BineFramePluginCaps *out_caps);
typedef BineFrameEvalStatus (*BineFramePluginDispatchUpscalerFn)(
    void *user_ctx, const BineUpscalerDispatchDesc *desc);
typedef BineFrameEvalStatus (*BineFramePluginDispatchDenoiserFn)(
    void *user_ctx, const BineRtDenoiserDispatchDesc *desc);
typedef BineFrameEvalStatus (*BineFramePluginDispatchFrameGenFn)(
    void *user_ctx, const BineFrameGenDispatchDesc *desc);
typedef int32_t (*BineFramePluginQueryVkExtensionsFn)(BineFramePluginVkExtensions *out_extensions);

typedef struct BineFramePluginVtable {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_FRAME_PTR_FIELD(const char *, name);
    uint32_t plugin_version;
    uint32_t reserved;
    BINE_FRAME_PTR_FIELD(BineFramePluginInitFn, init);
    BINE_FRAME_PTR_FIELD(BineFramePluginShutdownFn, shutdown);
    BINE_FRAME_PTR_FIELD(BineFramePluginQueryCapsFn, query_caps);
    BINE_FRAME_PTR_FIELD(BineFramePluginDispatchUpscalerFn, dispatch_upscaler);
    BINE_FRAME_PTR_FIELD(BineFramePluginDispatchDenoiserFn, dispatch_denoiser);
    BINE_FRAME_PTR_FIELD(BineFramePluginDispatchFrameGenFn, dispatch_frame_gen);
    /* Optional append-only v1 hook (present when struct_size >= sizeof(BineFramePluginVtable)). */
    BINE_FRAME_PTR_FIELD(BineFramePluginQueryVkExtensionsFn, query_required_vk_extensions);
} BineFramePluginVtable;

#define BINE_FRAME_PLUGIN_VTABLE_MIN_V1_SIZE \
    ((uint32_t)(offsetof(BineFramePluginVtable, dispatch_frame_gen) + 8u))

typedef const BineFramePluginVtable *(*BineFramePluginGetVtableFn)(void);

#if defined(BINE_FRAME_PLUGIN_IMPLEMENTATION)
/* Exported symbol implemented by every frame plugin shared library. */
BINE_FRAME_PLUGIN_EXPORT const BineFramePluginVtable *BineFramePluginGetVtable(void);
#else
/* Host side: resolve BINE_FRAME_PLUGIN_ENTRY_POINT via dlsym / GetProcAddress; do not dllexport. */
const BineFramePluginVtable *BineFramePluginGetVtable(void);
#endif

/* --- Layout stability checks (identical on x86-64, Linux i386, Windows x86) --- */
#if defined(__cplusplus)
#define BINE_FRAME_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_FRAME_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define BINE_FRAME_SA_CAT_(a, b) a##b
#define BINE_FRAME_SA_CAT(a, b) BINE_FRAME_SA_CAT_(a, b)
#define BINE_FRAME_STATIC_ASSERT(cond, msg) \
    typedef char BINE_FRAME_SA_CAT(bine_frame_sa_, __LINE__)[(cond) ? 1 : -1]
#endif

BINE_FRAME_STATIC_ASSERT(sizeof(BineFrameImage) == 56u, "BineFrameImage must be 56 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameImage, image) == 8u,
                         "BineFrameImage::image must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameImage, view) == 16u,
                         "BineFrameImage::view must be at offset 16");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameImage, reserved) == 52u,
                         "BineFrameImage::reserved must be at offset 52");

BINE_FRAME_STATIC_ASSERT(sizeof(BineUpscalerInputs) == 664u,
                         "BineUpscalerInputs must be 664 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerInputs, colour) == 8u,
                         "BineUpscalerInputs::colour must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerInputs, history_colour) == 288u,
                         "BineUpscalerInputs::history_colour must be at offset 288");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerInputs, camera_view) == 408u,
                         "BineUpscalerInputs::camera_view must be at offset 408");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerInputs, prev_view_proj) == 600u,
                         "BineUpscalerInputs::prev_view_proj must be at offset 600");

BINE_FRAME_STATIC_ASSERT(sizeof(BineUpscalerDispatchDesc) == 840u,
                         "BineUpscalerDispatchDesc must be 840 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerDispatchDesc, command_buffer) == 8u,
                         "BineUpscalerDispatchDesc::command_buffer must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerDispatchDesc, frame_index) == 24u,
                         "BineUpscalerDispatchDesc::frame_index must be at offset 24");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerDispatchDesc, inputs) == 48u,
                         "BineUpscalerDispatchDesc::inputs must be at offset 48");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerDispatchDesc, output_colour) == 712u,
                         "BineUpscalerDispatchDesc::output_colour must be at offset 712");
BINE_FRAME_STATIC_ASSERT(offsetof(BineUpscalerDispatchDesc, output_region_x) == 768u,
                         "BineUpscalerDispatchDesc::output_region_x must be at offset 768");

BINE_FRAME_STATIC_ASSERT(sizeof(BineRtDenoiserInputs) == 496u,
                         "BineRtDenoiserInputs must be 496 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserInputs, noisy_signal) == 8u,
                         "BineRtDenoiserInputs::noisy_signal must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserInputs, signal_kind) == 456u,
                         "BineRtDenoiserInputs::signal_kind must be at offset 456");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserInputs, reserved) == 492u,
                         "BineRtDenoiserInputs::reserved must be at offset 492");

BINE_FRAME_STATIC_ASSERT(sizeof(BineRtDenoiserDispatchDesc) == 600u,
                         "BineRtDenoiserDispatchDesc must be 600 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserDispatchDesc, command_buffer) == 8u,
                         "BineRtDenoiserDispatchDesc::command_buffer must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserDispatchDesc, frame_index) == 24u,
                         "BineRtDenoiserDispatchDesc::frame_index must be at offset 24");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserDispatchDesc, inputs) == 48u,
                         "BineRtDenoiserDispatchDesc::inputs must be at offset 48");
BINE_FRAME_STATIC_ASSERT(offsetof(BineRtDenoiserDispatchDesc, denoised_out) == 544u,
                         "BineRtDenoiserDispatchDesc::denoised_out must be at offset 544");

BINE_FRAME_STATIC_ASSERT(sizeof(BineFrameGenInputs) == 448u,
                         "BineFrameGenInputs must be 448 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameGenInputs, curr_colour) == 8u,
                         "BineFrameGenInputs::curr_colour must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameGenInputs, frame_index) == 416u,
                         "BineFrameGenInputs::frame_index must be at offset 416");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameGenInputs, reserved1) == 444u,
                         "BineFrameGenInputs::reserved1 must be at offset 444");

BINE_FRAME_STATIC_ASSERT(sizeof(BineFrameGenDispatchDesc) == 536u,
                         "BineFrameGenDispatchDesc must be 536 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameGenDispatchDesc, command_buffer) == 8u,
                         "BineFrameGenDispatchDesc::command_buffer must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameGenDispatchDesc, inputs) == 24u,
                         "BineFrameGenDispatchDesc::inputs must be at offset 24");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameGenDispatchDesc, output_colour) == 472u,
                         "BineFrameGenDispatchDesc::output_colour must be at offset 472");

BINE_FRAME_STATIC_ASSERT(sizeof(BineFramePluginCaps) == 40u,
                         "BineFramePluginCaps must be 40 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginCaps, required_channels) == 16u,
                         "BineFramePluginCaps::required_channels must be at offset 16");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginCaps, reserved) == 36u,
                         "BineFramePluginCaps::reserved must be at offset 36");

BINE_FRAME_STATIC_ASSERT(sizeof(BineFrameHostInfo) == 96u,
                         "BineFrameHostInfo must be 96 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameHostInfo, instance) == 8u,
                         "BineFrameHostInfo::instance must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameHostInfo, queue_family_index) == 40u,
                         "BineFrameHostInfo::queue_family_index must be at offset 40");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameHostInfo, get_instance_proc_addr) == 48u,
                         "BineFrameHostInfo::get_instance_proc_addr must be at offset 48");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFrameHostInfo, upscaler_assets_dir) == 88u,
                         "BineFrameHostInfo::upscaler_assets_dir must be at offset 88");

BINE_FRAME_STATIC_ASSERT(sizeof(BineFramePluginVkExtensions) == 32u,
                         "BineFramePluginVkExtensions must be 32 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginVkExtensions, instance_extensions) == 16u,
                         "BineFramePluginVkExtensions::instance_extensions must be at offset 16");
BINE_FRAME_STATIC_ASSERT(sizeof(BineFramePluginVtable) == 80u,
                         "BineFramePluginVtable must be 80 bytes");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginVtable, name) == 8u,
                         "BineFramePluginVtable::name must be at offset 8");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginVtable, init) == 24u,
                         "BineFramePluginVtable::init must be at offset 24");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginVtable, dispatch_frame_gen) == 64u,
                         "BineFramePluginVtable::dispatch_frame_gen must be at offset 64");
BINE_FRAME_STATIC_ASSERT(offsetof(BineFramePluginVtable, query_required_vk_extensions) == 72u,
                         "BineFramePluginVtable::query_required_vk_extensions must be at offset 72");

#undef BINE_FRAME_STATIC_ASSERT

/* --- Standalone C99 inline helpers ---------------------------------------- */

static inline void bine_frame_zero(void *memory, size_t size) {
    unsigned char *bytes = (unsigned char *)memory;
    size_t index;
    for (index = 0; index < size; ++index) {
        bytes[index] = 0;
    }
}

static inline uint64_t bine_frame_channel_bit(BineFrameChannel channel) {
    if ((uint32_t)channel >= 64u) {
        return 0u;
    }
    return ((uint64_t)1u) << (uint32_t)channel;
}

static inline void bine_frame_image_init(BineFrameImage *img) {
    if (img == NULL) {
        return;
    }
    bine_frame_zero(img, sizeof(*img));
    img->struct_size = (uint32_t)sizeof(*img);
    img->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    img->quality = (uint32_t)BINE_CHANNEL_QUALITY_MISSING;
}

static inline int bine_frame_image_usable(const BineFrameImage *img) {
    return img != NULL && img->struct_size >= sizeof(BineFrameImage) &&
           img->quality != (uint32_t)BINE_CHANNEL_QUALITY_MISSING && img->image != 0 &&
           img->view != 0;
}

static inline void bine_frame_plugin_caps_vtable_init(BineFramePluginCaps *caps) {
    if (caps == NULL) {
        return;
    }
    bine_frame_zero(caps, sizeof(*caps));
    caps->struct_size = (uint32_t)sizeof(*caps);
    caps->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
}

static inline void bine_frame_plugin_vk_extensions_init(BineFramePluginVkExtensions *ext) {
    if (ext == NULL) {
        return;
    }
    bine_frame_zero(ext, sizeof(*ext));
    ext->struct_size = (uint32_t)sizeof(*ext);
    ext->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
}

static inline void bine_frame_host_info_init(BineFrameHostInfo *host) {
    if (host == NULL) {
        return;
    }
    bine_frame_zero(host, sizeof(*host));
    host->struct_size = (uint32_t)sizeof(*host);
    host->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
}

static inline void bine_upscaler_inputs_init(BineUpscalerInputs *inputs) {
    if (inputs == NULL) {
        return;
    }
    bine_frame_zero(inputs, sizeof(*inputs));
    inputs->struct_size = (uint32_t)sizeof(*inputs);
    inputs->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    bine_frame_image_init(&inputs->colour);
    bine_frame_image_init(&inputs->depth);
    bine_frame_image_init(&inputs->motion_vectors);
    bine_frame_image_init(&inputs->reactive_mask);
    bine_frame_image_init(&inputs->exposure);
    bine_frame_image_init(&inputs->history_colour);
}

static inline void bine_upscaler_dispatch_desc_init(BineUpscalerDispatchDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_frame_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    desc->pre_exposure = 1.0f;
    bine_upscaler_inputs_init(&desc->inputs);
    bine_frame_image_init(&desc->output_colour);
    bine_frame_image_init(&desc->transparency_compose_mask);
}

static inline void bine_rt_denoiser_inputs_init(BineRtDenoiserInputs *inputs) {
    if (inputs == NULL) {
        return;
    }
    bine_frame_zero(inputs, sizeof(*inputs));
    inputs->struct_size = (uint32_t)sizeof(*inputs);
    inputs->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    bine_frame_image_init(&inputs->noisy_signal);
    bine_frame_image_init(&inputs->noisy_specular);
    bine_frame_image_init(&inputs->guide_albedo);
    bine_frame_image_init(&inputs->guide_specular_albedo);
    bine_frame_image_init(&inputs->guide_normal_roughness);
    bine_frame_image_init(&inputs->depth);
    bine_frame_image_init(&inputs->motion_vectors);
    bine_frame_image_init(&inputs->hit_distance);
}

static inline void bine_rt_denoiser_dispatch_desc_init(BineRtDenoiserDispatchDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_frame_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    bine_rt_denoiser_inputs_init(&desc->inputs);
    bine_frame_image_init(&desc->denoised_out);
}

static inline void bine_frame_gen_inputs_init(BineFrameGenInputs *inputs) {
    if (inputs == NULL) {
        return;
    }
    bine_frame_zero(inputs, sizeof(*inputs));
    inputs->struct_size = (uint32_t)sizeof(*inputs);
    inputs->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    bine_frame_image_init(&inputs->curr_colour);
    bine_frame_image_init(&inputs->prev_colour);
    bine_frame_image_init(&inputs->depth);
    bine_frame_image_init(&inputs->motion_vectors);
    bine_frame_image_init(&inputs->hudless_colour);
    bine_frame_image_init(&inputs->ui_overlay);
    bine_frame_image_init(&inputs->optical_flow_hint);
}

static inline void bine_frame_gen_dispatch_desc_init(BineFrameGenDispatchDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_frame_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_FRAME_PLUGIN_ABI_VERSION;
    bine_frame_gen_inputs_init(&desc->inputs);
    bine_frame_image_init(&desc->output_colour);
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BINE_FRAME_PLUGIN_H */

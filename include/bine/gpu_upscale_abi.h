/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 GPU Upscaling, Frame Generation, Post-Processing & Capture ABI
 * (`include/bine/gpu_upscale_abi.h`).
 *
 * Platform-neutral, pure C99 ABI between `BineCore` (`libbine_core.so` / `bine_core.dll`)
 * and frontends, Vulkan layers, or diagnostic tools (`bine-ps4`, `bine-host`, `bine-replay`,
 * `VkLayer_bine_shader_mods`) covering:
 *   - Temporal & spatial upscaling engines: FSR 3.1, FSR 4 (v07 INT8/DOT4 & 4.1.1 FP8/INT8
 *     Vulkan replay), AMD FSR SDK 2.4 runtime bridge, NVIDIA DLSS Super Resolution bridge,
 *     native-resolution TAA + RCAS sharpening, and spatial FSR 1 (EASU + RCAS)
 *   - Multi-provider Frame Generation: FSR 3.1 optical-flow interpolation (sync & async compute
 *     queue), NVIDIA DLSS-G (2x..4x), AMD FSR 4.0.2 FG, and display LUT post-application
 *   - Post-processing & AO passes: SMAA 1x (edges / blending weights / neighborhood blend) and
 *     GT-VBAO (visibility-bitmask ambient occlusion + bilateral denoise + debug overlay)
 *   - Camera & object motion pipelines: 3x4/4x4 camera pose tracking, v2 universal camera
 *     extraction & reprojection verification, depth-reprojected camera motion compute pass,
 *     and BDA-backed per-object / instanced vertex motion ring & render target pool
 *   - Neutral `SceneTargets` dynamic-resolution proxy pool & graphics depth/stencil resampler
 *   - Platform-neutral capture & diagnostics: RenderDoc in-app capture API, pooled VMA raw
 *     frame/screenshot dumpers, PPM/PAM image loader/writer & SSIM/PSNR/CIELAB diff metrics,
 *     and `.binecap` / `.btrace` deterministic container codecs
 *
 * Strictly accepts only neutral raw Vulkan handles (`BineGpuVkImage`, `BineGpuVkImageView`,
 * `BineGpuVkBuffer`, `BineGpuVkCommandBuffer`, `BineGpuVkSampler`, `BineGpuVkSemaphore`,
 * `BineVkInstanceHandle`) and versioned POD descriptors — zero `VideoCore::*`, guest memory,
 * or platform-specific types.
 *
 * Self-contained C99 header: compiles standalone without `<vulkan/vulkan.h>` and interoperates
 * seamlessly when `<vulkan/vulkan.h>` is included before or after this header (or when
 * `BINE_GPU_UPSCALE_ABI_INCLUDE_VULKAN` is defined). All structs are POD, start with
 * `struct_size` and `abi_version`, align 64-bit and `BINE_PTR_FIELD` members on 8-byte
 * boundaries, and share identical sizes and offsets across 32-bit and 64-bit targets.
 */
#ifndef BINE_GPU_UPSCALE_ABI_H
#define BINE_GPU_UPSCALE_ABI_H

#if defined(BINE_GPU_UPSCALE_ABI_INCLUDE_VULKAN) && !defined(BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN)
#define BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN 1
#endif

#include "base.h"
#include "gpu_vulkan_abi.h"

#if defined(BINE_GPU_UPSCALE_ABI_INCLUDE_VULKAN) && !defined(VK_VERSION_1_0) && !defined(VULKAN_H_)
#include <vulkan/vulkan.h>
#endif

/* Additional non-dispatchable Vulkan handles used by upscaling/LUT/profiling passes:
 * 8 bytes on both 64-bit (`struct Vk*_T *`) and 32-bit (`uint64_t`), matching
 * `VK_DEFINE_NON_DISPATCHABLE_HANDLE` in `<vulkan/vulkan_core.h>`. */
#ifndef BINE_GPU_VK_SAMPLER_DEFINED
#define BINE_GPU_VK_SAMPLER_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkSampler_T *BineGpuVkSampler;
#else
typedef uint64_t BineGpuVkSampler;
#endif
#endif

#ifndef BINE_GPU_VK_QUERY_POOL_DEFINED
#define BINE_GPU_VK_QUERY_POOL_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkQueryPool_T *BineGpuVkQueryPool;
#else
typedef uint64_t BineGpuVkQueryPool;
#endif
#endif

#ifndef BINE_GPU_VK_PIPELINE_DEFINED
#define BINE_GPU_VK_PIPELINE_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkPipeline_T *BineGpuVkPipeline;
#else
typedef uint64_t BineGpuVkPipeline;
#endif
#endif

BINE_EXTERN_C_BEGIN

#define BINE_GPU_UPSCALE_ABI_VERSION 1u
#define BINE_GPU_UPSCALE_ENTRY_SYMBOL "bine_gpu_upscale_get_api"

/* Maximum generated frames per rendered frame pair (DLSS 4x = 3 interpolated frames). */
#define BINE_UPSCALE_MAX_GENERATED_FRAMES 3u
#define BINE_FSR411_FRAMES_IN_FLIGHT 8u

/* Opaque backend object handles owned by `BineCore` (`libbine_core.so`). */
typedef struct BineFsr411Opaque BineFsr411Opaque;
typedef struct BineFsr4Opaque BineFsr4Opaque;
typedef struct BineFsrAmdOpaque BineFsrAmdOpaque;
typedef struct BineFgAmdOpaque BineFgAmdOpaque;
typedef struct BineSmaaOpaque BineSmaaOpaque;
typedef struct BineVbaoOpaque BineVbaoOpaque;
typedef struct BineCameraMotionOpaque BineCameraMotionOpaque;
typedef struct BineObjectMotionOpaque BineObjectMotionOpaque;
typedef struct BineSceneTargetsOpaque BineSceneTargetsOpaque;
typedef struct BineFrameGenOpaque BineFrameGenOpaque;
typedef struct BineUpscalerOpaque BineUpscalerOpaque;
typedef struct BineCapDecodedOpaque BineCapDecodedOpaque;
typedef struct BineTraceDecodedOpaque BineTraceDecodedOpaque;

typedef BineFsr411Opaque *BineFsr411Handle;
typedef BineFsr4Opaque *BineFsr4Handle;
typedef BineFsrAmdOpaque *BineFsrAmdHandle;
typedef BineFgAmdOpaque *BineFgAmdHandle;
typedef BineSmaaOpaque *BineSmaaHandle;
typedef BineVbaoOpaque *BineVbaoHandle;
typedef BineCameraMotionOpaque *BineCameraMotionHandle;
typedef BineObjectMotionOpaque *BineObjectMotionHandle;
typedef BineSceneTargetsOpaque *BineSceneTargetsHandle;
typedef BineFrameGenOpaque *BineFrameGenHandle;
typedef BineUpscalerOpaque *BineUpscalerHandle;
typedef BineCapDecodedOpaque *BineCapDecodedHandle;
typedef BineTraceDecodedOpaque *BineTraceDecodedHandle;

/* Upscaler backend kind (`BbSettings::Upscaler` values). */
typedef enum BineUpscalerKind {
    BINE_UPSCALER_KIND_OFF     = 0,
    BINE_UPSCALER_KIND_FSR3    = 1,
    BINE_UPSCALER_KIND_FSR4    = 2,
    BINE_UPSCALER_KIND_FSR411  = 3,
    BINE_UPSCALER_KIND_TAA     = 4,
    BINE_UPSCALER_KIND_DLSS    = 5,
    BINE_UPSCALER_KIND_FSR1    = 6,
    BINE_UPSCALER_KIND_FSR_AMD = 7,
    BINE_UPSCALER_KIND_COUNT   = 8
} BineUpscalerKind;

/* Quality preset (`BbSettings::Preset` values). */
typedef enum BineUpscalePreset {
    BINE_UPSCALE_PRESET_NATIVE_AA         = 0,
    BINE_UPSCALE_PRESET_QUALITY           = 1,
    BINE_UPSCALE_PRESET_BALANCED          = 2,
    BINE_UPSCALE_PRESET_PERFORMANCE       = 3,
    BINE_UPSCALE_PRESET_ULTRA_PERFORMANCE = 4,
    BINE_UPSCALE_PRESET_COUNT             = 5
} BineUpscalePreset;

/* Frame generation provider (`BbSettings::FrameGen` values). */
typedef enum BineFrameGenProvider {
    BINE_FRAME_GEN_OFF     = 0,
    BINE_FRAME_GEN_FSR3    = 1,
    BINE_FRAME_GEN_DLSS    = 2,
    BINE_FRAME_GEN_FSR_AMD = 3,
    BINE_FRAME_GEN_COUNT   = 4
} BineFrameGenProvider;

/* Scene draw classification returned by `hints_classify_scene_draw`. */
typedef enum BineUpscaleSceneDrawClass {
    BINE_SCENE_DRAW_NONE      = 0,
    BINE_SCENE_DRAW_BLENDED   = 1,
    BINE_SCENE_DRAW_COMPOSITE = 2
} BineUpscaleSceneDrawClass;

/* Universal v2 camera tracker mode (`BB_V2_UNIVERSAL_CAMERA`). */
typedef enum BineV2CameraMode {
    BINE_V2_CAMERA_OFF    = 0,
    BINE_V2_CAMERA_ON     = 1,
    BINE_V2_CAMERA_VERIFY = 2
} BineV2CameraMode;

/* Image file format selector for `image_diff_load_file` / `image_diff_save_file`. */
typedef enum BineCaptureImageFileKind {
    BINE_CAPTURE_IMAGE_AUTO = 0,
    BINE_CAPTURE_IMAGE_PPM  = 1,
    BINE_CAPTURE_IMAGE_PAM  = 2
} BineCaptureImageFileKind;

/* --------------------------------------------------------------------------------------------- */
/* Pluggable scheduler, command-recording, deferred-destruction & profiler callback table        */
/* --------------------------------------------------------------------------------------------- */

typedef void (*BineUpscaleRecordCmdFn)(void *record_ctx, BineGpuVkCommandBuffer cmdbuf);
typedef void (*BineUpscaleDeferTaskFn)(void *defer_ctx);

typedef uint64_t (*BineUpscaleCurrentTickFn)(void *user_data);
typedef int32_t (*BineUpscaleIsTickFreeFn)(void *user_data, uint64_t tick);
typedef void (*BineUpscaleWaitTickFn)(void *user_data, uint64_t tick);
typedef void (*BineUpscaleVoidHookFn)(void *user_data);
typedef BineGpuVkCommandBuffer (*BineUpscaleGetCmdBufFn)(void *user_data);
typedef BineGpuVkSemaphore (*BineUpscaleGetSemaphoreFn)(void *user_data);
typedef void (*BineUpscaleScheduleRecordFn)(void *user_data, const char *crumb_name,
                                            BineUpscaleRecordCmdFn fn, void *record_ctx);
typedef void (*BineUpscaleScheduleDeferFn)(void *user_data, int32_t high_priority,
                                           BineUpscaleDeferTaskFn fn, void *defer_ctx);
typedef void (*BineUpscaleReleaseViewFn)(void *user_data, BineGpuVkImageView view);
typedef void (*BineUpscaleProfileMarkFn)(void *user_data, uint64_t zone_id, const char *label);
typedef void (*BineUpscaleNoteTimelineFn)(void *user_data, BineGpuVkSemaphore semaphore);
typedef void (*BineUpscaleRecordAsyncSubmitFn)(void *user_data, BineGpuVkSemaphore wait_sem0,
                                               uint64_t wait_val0, BineGpuVkSemaphore wait_sem1,
                                               uint64_t wait_val1, BineGpuVkSemaphore signal_sem,
                                               uint64_t signal_val);

typedef struct BineUpscaleSyncOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(void *, user_data);
    BINE_PTR_FIELD(BineUpscaleCurrentTickFn, current_tick);
    BINE_PTR_FIELD(BineUpscaleIsTickFreeFn, is_tick_free);
    BINE_PTR_FIELD(BineUpscaleWaitTickFn, wait_tick);
    BINE_PTR_FIELD(BineUpscaleVoidHookFn, wait_submitted_work);
    BINE_PTR_FIELD(BineUpscaleVoidHookFn, finish);
    BINE_PTR_FIELD(BineUpscaleCurrentTickFn, flush);
    BINE_PTR_FIELD(BineUpscaleWaitTickFn, wait_submitted);
    BINE_PTR_FIELD(BineUpscaleVoidHookFn, end_rendering);
    BINE_PTR_FIELD(BineUpscaleGetCmdBufFn, get_command_buffer);
    BINE_PTR_FIELD(BineUpscaleGetSemaphoreFn, get_work_semaphore);
    BINE_PTR_FIELD(BineUpscaleScheduleRecordFn, record_commands);
    BINE_PTR_FIELD(BineUpscaleScheduleDeferFn, defer_operation);
    BINE_PTR_FIELD(BineUpscaleReleaseViewFn, on_release_external_view);
    BINE_PTR_FIELD(BineUpscaleProfileMarkFn, on_gpu_profile_mark);
    BINE_PTR_FIELD(BineUpscaleNoteTimelineFn, on_note_timeline);
    BINE_PTR_FIELD(BineUpscaleVoidHookFn, lock_submit);
    BINE_PTR_FIELD(BineUpscaleVoidHookFn, unlock_submit);
    BINE_PTR_FIELD(BineUpscaleRecordAsyncSubmitFn, on_record_async_submit);
} BineUpscaleSyncOps;

BINE_STATIC_ASSERT(sizeof(BineUpscaleSyncOps) == 160u, "BineUpscaleSyncOps must be 160 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Common neutral raw Vulkan image/view POD descriptor                                           */
/* --------------------------------------------------------------------------------------------- */

typedef struct BineUpscaleImageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    BineGpuVkImageView view;
    uint32_t format; /* VkFormat */
    uint32_t aspect; /* VkImageAspectFlags */
    uint32_t usage;  /* VkImageUsageFlags */
    int32_t layout;  /* VkImageLayout */
    uint32_t width;
    uint32_t height;
} BineUpscaleImageDesc;

BINE_STATIC_ASSERT(sizeof(BineUpscaleImageDesc) == 48u, "BineUpscaleImageDesc must be 48 bytes");
BINE_STATIC_ASSERT(offsetof(BineUpscaleImageDesc, image) == 8u,
                   "BineUpscaleImageDesc::image must sit at offset 8");

/* --------------------------------------------------------------------------------------------- */
/* DLSS Super Resolution & DLSS Frame Generation POD descriptors                                 */
/* --------------------------------------------------------------------------------------------- */

typedef struct BineDlssFeatureDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;
    int32_t quality;
    int32_t hdr;
} BineDlssFeatureDesc;

BINE_STATIC_ASSERT(sizeof(BineDlssFeatureDesc) == 32u, "BineDlssFeatureDesc must be 32 bytes");

typedef struct BineDlssEvalDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc color;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc motion;
    BineUpscaleImageDesc output;
    float jitter_x;
    float jitter_y;
    float frame_ms;
    float sharpness;
    int32_t reset;
    uint32_t reserved;
} BineDlssEvalDesc;

BINE_STATIC_ASSERT(sizeof(BineDlssEvalDesc) == 224u, "BineDlssEvalDesc must be 224 bytes");

typedef struct BineDlssFrameGenDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t width;
    uint32_t height;
    uint32_t format; /* VkFormat */
    uint32_t render_width;
    uint32_t render_height;
    uint32_t reserved;
} BineDlssFrameGenDesc;

BINE_STATIC_ASSERT(sizeof(BineDlssFrameGenDesc) == 32u, "BineDlssFrameGenDesc must be 32 bytes");

typedef struct BineDlssFrameGenEvalDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc backbuffer;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc motion;
    BineUpscaleImageDesc output;
    BineUpscaleImageDesc hudless;
    float jitter_x;
    float jitter_y;
    float camera_near;
    float camera_far;
    float camera_fov;
    float camera_position[3];
    float camera_up[3];
    float camera_right[3];
    float camera_forward[3];
    int32_t depth_inverted;
    int32_t has_matrices;
    int32_t reset;
    uint32_t count;
    uint32_t index;
    float view_to_clip[16];
    float clip_to_prev_clip[16];
    float prev_clip_to_clip[16];
} BineDlssFrameGenEvalDesc;

BINE_STATIC_ASSERT(sizeof(BineDlssFrameGenEvalDesc) == 528u,
                   "BineDlssFrameGenEvalDesc must be 528 bytes");

/* --------------------------------------------------------------------------------------------- */
/* FSR 4.1.1 Vulkan Replay, FSR 4 v07 INT8/DOT4 & AMD FSR SDK 2.4 POD descriptors                */
/* --------------------------------------------------------------------------------------------- */

enum {
    BINE_FSR4_FRAME_ULTRA_PERFORMANCE = 1u << 0,
    BINE_FSR4_FRAME_SHARPEN           = 1u << 1,
    BINE_FSR4_FRAME_SKIP_RCAS         = 1u << 2,
    BINE_FSR4_FRAME_LEAN              = 1u << 3,
    BINE_FSR4_FRAME_RESET             = 1u << 4,
    BINE_FSR4_FRAME_AUTO_EXPOSURE     = 1u << 5,
    BINE_FSR4_FRAME_MOTION_Y_FLIP     = 1u << 6
};

typedef struct BineFsr411Config {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t fp8_matrices;
    int32_t fp16_matrices;
    int32_t integrated;
    uint32_t reserved;
    BINE_PTR_FIELD(const char *, assets_dir);
    BINE_PTR_FIELD(const char *, model_name);
} BineFsr411Config;

BINE_STATIC_ASSERT(sizeof(BineFsr411Config) == 40u, "BineFsr411Config must be 40 bytes");

typedef struct BineFsr411FrameDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkCommandBuffer, cmdbuf);
    BineUpscaleImageDesc color;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc motion;
    BineUpscaleImageDesc output;
    uint32_t render_width;
    uint32_t render_height;
    float jitter[2];
    float motion_scale[2];
    float pre_exposure;
    float sharpness;
    uint32_t flags;     /* BINE_FSR4_FRAME_* */
    uint32_t ring_slot; /* 0..BINE_FSR411_FRAMES_IN_FLIGHT-1 or 0xFFFFFFFFu */
} BineFsr411FrameDesc;

BINE_STATIC_ASSERT(sizeof(BineFsr411FrameDesc) == 248u, "BineFsr411FrameDesc must be 248 bytes");

typedef struct BineFsr4FrameDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkCommandBuffer, cmdbuf);
    BineUpscaleImageDesc color;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc motion;
    BineUpscaleImageDesc output;
    uint32_t render_width;
    uint32_t render_height;
    int32_t preset;        /* BineUpscalePreset */
    int32_t provider_kind; /* BINE_UPSCALER_KIND_FSR4 / FSR411 / FSR_AMD */
    int32_t fsr4_model;    /* BbSettings::Fsr4Model */
    uint32_t flags;        /* BINE_FSR4_FRAME_* */
    float jitter[2];
    float frame_ms;
    float near_plane;
    float far_plane;
    float vertical_fov;
    float sharpness;
    uint32_t reserved;
} BineFsr4FrameDesc;

BINE_STATIC_ASSERT(sizeof(BineFsr4FrameDesc) == 264u, "BineFsr4FrameDesc must be 264 bytes");

typedef struct BineFgAmdFrameDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkCommandBuffer, cmdbuf);
    BineUpscaleImageDesc color;
    BineUpscaleImageDesc hudless;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc motion;
    BineUpscaleImageDesc output;
    float jitter[2];
    float frame_ms;
    float near_plane;
    float far_plane;
    float vertical_fov;
    float camera_position[3];
    float camera_up[3];
    float camera_right[3];
    float camera_forward[3];
    int32_t reset;
    uint32_t reserved;
    uint64_t frame_id;
} BineFgAmdFrameDesc;

BINE_STATIC_ASSERT(sizeof(BineFgAmdFrameDesc) == 344u, "BineFgAmdFrameDesc must be 344 bytes");

typedef struct BineFsr4StatusOut {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t fsr4_models_available;
    uint32_t fsr_amd_models;
    int32_t is_fatal;
    int32_t is_amd_available;
    BINE_PTR_FIELD(const char *, fsr4_model_active);
    BINE_PTR_FIELD(const char *, fsr_amd_provider);
    BINE_PTR_FIELD(const char *, problem);
} BineFsr4StatusOut;

BINE_STATIC_ASSERT(sizeof(BineFsr4StatusOut) == 48u, "BineFsr4StatusOut must be 48 bytes");

/* --------------------------------------------------------------------------------------------- */
/* GT-VBAO Ambient Occlusion & Bilateral Blur POD descriptors                                    */
/* --------------------------------------------------------------------------------------------- */

typedef struct BineVbaoAoPassDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc ao_target;
    BineUpscaleImageDesc normals;
    float view[12];
    float proj[4];
    uint32_t render_width;
    uint32_t render_height;
    int32_t temporal;
    int32_t has_normals;
    float radius;
    float thickness;
    float power;
    int32_t blur_taps;
    float blur_depth;
    float blur_normal;
} BineVbaoAoPassDesc;

BINE_STATIC_ASSERT(sizeof(BineVbaoAoPassDesc) == 256u, "BineVbaoAoPassDesc must be 256 bytes");

typedef struct BineVbaoDebugViewDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc ao_target;
    BineUpscaleImageDesc output;
    uint32_t ao_width;
    uint32_t ao_height;
    int32_t own_barriers;
    uint32_t reserved;
} BineVbaoDebugViewDesc;

BINE_STATIC_ASSERT(sizeof(BineVbaoDebugViewDesc) == 120u,
                   "BineVbaoDebugViewDesc must be 120 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Camera Motion, V2 Universal Camera Tracker & Upscaler Hints POD descriptors                   */
/* --------------------------------------------------------------------------------------------- */

typedef struct BineCameraPoseDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    float view[12];
    float inv_view[12];
    float proj[4];
    int32_t valid;
    int32_t translation_known;
} BineCameraPoseDesc;

BINE_STATIC_ASSERT(sizeof(BineCameraPoseDesc) == 128u, "BineCameraPoseDesc must be 128 bytes");

typedef struct BineCameraMotionRecordDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImageView depth_view;
    BineGpuVkImageView motion_view;
    BineGpuVkImageView object_motion_view;
    uint32_t width;
    uint32_t height;
    int32_t object_valid;
    uint32_t reserved;
} BineCameraMotionRecordDesc;

BINE_STATIC_ASSERT(sizeof(BineCameraMotionRecordDesc) == 48u,
                   "BineCameraMotionRecordDesc must be 48 bytes");

typedef struct BineCameraOverlayDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage depth_image;
    BineGpuVkImage color_image;
    uint32_t depth_format;
    uint32_t color_format;
    uint32_t width;
    uint32_t height;
    uint32_t mode;
    uint32_t reserved;
} BineCameraOverlayDesc;

BINE_STATIC_ASSERT(sizeof(BineCameraOverlayDesc) == 48u,
                   "BineCameraOverlayDesc must be 48 bytes");

typedef struct BineUpscaleStageHints {
    uint32_t struct_size;
    uint32_t abi_version;
    uint8_t vs_role;
    uint8_t ps_class;
    uint8_t screen_sampling;
    uint8_t mrt_color_mask;
    uint8_t mrt_normal_mask;
    uint8_t mrt_depth_vel_mask;
    uint8_t reserved[2];
    uint64_t surface_uv_mask[2];
    uint64_t sampler_surface_mask[2];
} BineUpscaleStageHints;

BINE_STATIC_ASSERT(sizeof(BineUpscaleStageHints) == 48u,
                   "BineUpscaleStageHints must be 48 bytes");

typedef struct BineUpscaleDrawStateDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t blend;
    int32_t depth_write;
    int32_t small_draw;
    uint32_t reserved;
} BineUpscaleDrawStateDesc;

BINE_STATIC_ASSERT(sizeof(BineUpscaleDrawStateDesc) == 24u,
                   "BineUpscaleDrawStateDesc must be 24 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Per-Object & Instanced Motion Vector BDA Engine POD descriptors                               */
/* --------------------------------------------------------------------------------------------- */

enum {
    BINE_OBJ_MOTION_DRAW_INDEXED              = 1u << 0,
    BINE_OBJ_MOTION_DRAW_SMALL_SKELETON       = 1u << 1,
    BINE_OBJ_MOTION_DRAW_SKINNED_NO_SIGNATURE = 1u << 2,
    BINE_OBJ_MOTION_DRAW_HAS_ANCHOR           = 1u << 3
};

typedef struct BineObjectMotionConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t frame_slots;
    uint32_t params_per_frame;
    uint32_t table_entries_per_frame;
    uint32_t vertices_per_frame; /* 0 = auto from VRAM budget / BB_MOTION_VERTICES_MI */
    int32_t enabled;
    uint32_t reserved;
    BINE_PTR_FIELD(const char *, replay_cache_path);
} BineObjectMotionConfig;

BINE_STATIC_ASSERT(sizeof(BineObjectMotionConfig) == 40u,
                   "BineObjectMotionConfig must be 40 bytes");

typedef struct BineObjectMotionDrawDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vs_hash;
    uint64_t vertex_binding_hash;
    uint64_t vertex_content_hash;
    uint64_t index_address;
    uint64_t index_hash;
    uint64_t transform_hash;
    uint64_t bone_hash;
    uint32_t index_type;
    uint32_t num_indices;
    uint32_t min_index;
    uint32_t max_index;
    int32_t vertex_offset;
    uint32_t first_instance;
    uint32_t num_instances;
    uint32_t flags; /* BINE_OBJ_MOTION_DRAW_* */
    float anchor_x;
    float anchor_y;
    float anchor_z;
    uint32_t reserved;
} BineObjectMotionDrawDesc;

BINE_STATIC_ASSERT(sizeof(BineObjectMotionDrawDesc) == 112u,
                   "BineObjectMotionDrawDesc must be 112 bytes");

typedef struct BineObjectMotionTargetOut {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    BineGpuVkImageView view;
    int32_t layout; /* VkImageLayout */
    int32_t is_clear;
    uint32_t width;
    uint32_t height;
} BineObjectMotionTargetOut;

BINE_STATIC_ASSERT(sizeof(BineObjectMotionTargetOut) == 40u,
                   "BineObjectMotionTargetOut must be 40 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Neutral SceneTargets Proxy Pool & Depth/Stencil Resampler POD descriptors                     */
/* --------------------------------------------------------------------------------------------- */

enum {
    BINE_SCENE_IMAGE_IS_DEPTH   = 1u << 0,
    BINE_SCENE_IMAGE_IS_BLOCK   = 1u << 1,
    BINE_SCENE_IMAGE_HAS_PROXY  = 1u << 2,
    BINE_SCENE_IMAGE_NO_TRANSIT = 1u << 3
};

typedef struct BineSceneNativeImageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t uid;
    BineGpuVkImage native_image;
    uint32_t pixel_format;   /* Logical VkFormat */
    uint32_t backing_format; /* Backing VkImageCreateInfo::format */
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t num_samples;
    uint32_t usage_flags;  /* VkImageUsageFlags */
    uint32_t create_flags; /* VkImageCreateFlags */
    uint32_t aspect_mask;  /* VkImageAspectFlags */
    uint32_t flags;        /* BINE_SCENE_IMAGE_* */
} BineSceneNativeImageDesc;

BINE_STATIC_ASSERT(sizeof(BineSceneNativeImageDesc) == 72u,
                   "BineSceneNativeImageDesc must be 72 bytes");

typedef struct BineSceneViewDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t format; /* VkFormat */
    uint32_t base_mip;
    uint32_t mip_count;
    int32_t is_storage;
    uint32_t swizzle_r; /* VkComponentSwizzle */
    uint32_t swizzle_g;
    uint32_t swizzle_b;
    uint32_t swizzle_a;
} BineSceneViewDesc;

BINE_STATIC_ASSERT(sizeof(BineSceneViewDesc) == 40u, "BineSceneViewDesc must be 40 bytes");

typedef struct BineSceneTargetOut {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    BineGpuVkImageView view;
    int32_t layout; /* VkImageLayout */
    uint32_t usage; /* VkImageUsageFlags */
    uint32_t width;
    uint32_t height;
} BineSceneTargetOut;

BINE_STATIC_ASSERT(sizeof(BineSceneTargetOut) == 40u, "BineSceneTargetOut must be 40 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Frame Generation POD descriptors                                                              */
/* --------------------------------------------------------------------------------------------- */

typedef struct BineFrameGenSceneDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc color;
    BineUpscaleImageDesc depth;
    BineUpscaleImageDesc motion;
    uint32_t render_width;
    uint32_t render_height;
    float jitter_x;
    float jitter_y;
    float frame_ms;
    float camera_near;
    float camera_far;
    float vertical_fov;
    float camera_position[3];
    float camera_up[3];
    float camera_right[3];
    float camera_forward[3];
    int32_t reset;
    int32_t has_matrices;
    float view_to_clip[16];
    float clip_to_prev_clip[16];
    float prev_clip_to_clip[16];
} BineFrameGenSceneDesc;

BINE_STATIC_ASSERT(sizeof(BineFrameGenSceneDesc) == 432u,
                   "BineFrameGenSceneDesc must be 432 bytes");

typedef struct BineFrameGenOutputDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    BineGpuVkImageView view;
    BineGpuVkSemaphore wait_semaphore;
    uint64_t wait_value;
    uint64_t frame;
    uint32_t format; /* VkFormat */
    uint32_t width;
    uint32_t height;
    uint32_t target;
    BineGpuVkImageView lut_view;
    BineGpuVkSampler lut_sampler;
    int32_t lut_layout; /* VkImageLayout */
    uint32_t reserved;
} BineFrameGenOutputDesc;

BINE_STATIC_ASSERT(sizeof(BineFrameGenOutputDesc) == 88u,
                   "BineFrameGenOutputDesc must be 88 bytes");

typedef struct BineFrameGenStatusOut {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t effective_provider;
    uint32_t wanted_count;
    int32_t is_async;
    uint32_t failed_mask;
    BINE_PTR_FIELD(const char *, fsr_problem);
    BINE_PTR_FIELD(const char *, dlss_problem);
    BINE_PTR_FIELD(const char *, amd_problem);
    BINE_PTR_FIELD(const char *, amd_provider);
} BineFrameGenStatusOut;

BINE_STATIC_ASSERT(sizeof(BineFrameGenStatusOut) == 56u,
                   "BineFrameGenStatusOut must be 56 bytes");

/* --------------------------------------------------------------------------------------------- */
/* TemporalUpscaler Core Engine POD descriptors                                                  */
/* --------------------------------------------------------------------------------------------- */

enum {
    BINE_UPSCALER_PARAM_JITTER_ON            = 1u << 0,
    BINE_UPSCALER_PARAM_SHARPEN_ON           = 1u << 1,
    BINE_UPSCALER_PARAM_REACTIVE_ON          = 1u << 2,
    BINE_UPSCALER_PARAM_FSR4_AUTO_EXPOSURE   = 1u << 3,
    BINE_UPSCALER_PARAM_FSR4_INVERT_JITTER   = 1u << 4,
    BINE_UPSCALER_PARAM_FSR4_LINEAR          = 1u << 5,
    BINE_UPSCALER_PARAM_FSR4_LEAN            = 1u << 6,
    BINE_UPSCALER_PARAM_FSR4_MOTION_Y_FLIP   = 1u << 7,
    BINE_UPSCALER_PARAM_INVERT_FSR_JITTER    = 1u << 8,
    BINE_UPSCALER_PARAM_DEBUG_REACTIVE_FORCE = 1u << 9
};

typedef struct BineUpscalerConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t target_width;
    uint32_t target_height;
    uint32_t render_width;
    uint32_t render_height;
    int32_t scaled_session;
    int32_t hybrid;
    BINE_PTR_FIELD(const char *, fsr411_assets_dir);
} BineUpscalerConfig;

BINE_STATIC_ASSERT(sizeof(BineUpscalerConfig) == 40u, "BineUpscalerConfig must be 40 bytes");

typedef struct BineUpscalerRuntimeParams {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t upscaler;      /* BineUpscalerKind */
    int32_t preset;        /* BineUpscalePreset */
    int32_t anti_aliasing; /* BbSettings::AntiAliasing */
    int32_t debug_view;    /* BbSettings::DebugView */
    int32_t fsr4_model;    /* BbSettings::Fsr4Model */
    uint32_t output_width;
    uint32_t output_height;
    float sharpness;
    float reactive_scale;
    float reactive_max;
    float reactive_threshold;
    float mip_bias_offset;
    uint32_t flags;     /* BINE_UPSCALER_PARAM_* */
    uint32_t taa_flags; /* Optional TAA diagnostic/technique bits */
} BineUpscalerRuntimeParams;

BINE_STATIC_ASSERT(sizeof(BineUpscalerRuntimeParams) == 64u,
                   "BineUpscalerRuntimeParams must be 64 bytes");

typedef struct BineUpscalerHdrRunDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc scene_color;
    BineUpscaleImageDesc input_color;
    BineUpscaleImageDesc input_depth;
    BineGpuVkImage object_motion_image;
    BineGpuVkImageView object_motion_view;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t output_width;
    uint32_t output_height;
    uint64_t gpu_frame_number;
} BineUpscalerHdrRunDesc;

BINE_STATIC_ASSERT(sizeof(BineUpscalerHdrRunDesc) == 192u,
                   "BineUpscalerHdrRunDesc must be 192 bytes");

typedef struct BineUpscalerScaledRunDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc input_color;
    BineUpscaleImageDesc input_depth;
    BineUpscaleImageDesc scene_depth_for_ui;
    BineGpuVkImage object_motion_image;
    BineGpuVkImageView object_motion_view;
    uint32_t scene_width;
    uint32_t scene_height;
    uint32_t source_width;
    uint32_t source_height;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t ui_color_format;
    uint32_t ui_depth_format;
    uint64_t gpu_frame_number;
} BineUpscalerScaledRunDesc;

BINE_STATIC_ASSERT(sizeof(BineUpscalerScaledRunDesc) == 208u,
                   "BineUpscalerScaledRunDesc must be 208 bytes");

typedef struct BineUpscalerUiOnlyDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineUpscaleImageDesc source_color;
    BineUpscaleImageDesc scene_depth_for_ui;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t ui_color_format;
    uint32_t ui_depth_format;
    int32_t has_scene_depth;
    int32_t run_smaa;
} BineUpscalerUiOnlyDesc;

BINE_STATIC_ASSERT(sizeof(BineUpscalerUiOnlyDesc) == 128u,
                   "BineUpscalerUiOnlyDesc must be 128 bytes");

typedef struct BineUpscalerStatusOut {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t active_upscaler;
    int32_t has_failed;
    int32_t fsr4_waiting;
    int32_t fsr4_failed;
    int32_t dlss_failed;
    int32_t is_amd_available;
    uint32_t fsr4_models_available;
    uint32_t fsr_amd_models;
    BINE_PTR_FIELD(const char *, fsr4_problem);
    BINE_PTR_FIELD(const char *, fsr4_model_active);
    BINE_PTR_FIELD(const char *, fsr_amd_provider);
} BineUpscalerStatusOut;

BINE_STATIC_ASSERT(sizeof(BineUpscalerStatusOut) == 64u,
                   "BineUpscalerStatusOut must be 64 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Capture, RenderDoc, Pooled Raw Frame Dumper, ImageDiff & .binecap / .btrace POD descriptors   */
/* --------------------------------------------------------------------------------------------- */

typedef struct BineDumpImageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    uint32_t width;
    uint32_t height;
    uint32_t bytes_per_pixel;
    uint32_t aspect; /* VkImageAspectFlagBits */
    BINE_PTR_FIELD(const char *, name);
    BINE_PTR_FIELD(const char *, format_tag);
} BineDumpImageDesc;

BINE_STATIC_ASSERT(sizeof(BineDumpImageDesc) == 48u, "BineDumpImageDesc must be 48 bytes");

typedef struct BineImageDiffImageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t width;
    uint32_t height;
    BINE_PTR_FIELD(const uint8_t *, rgba);
    uint64_t rgba_size;
} BineImageDiffImageDesc;

BINE_STATIC_ASSERT(sizeof(BineImageDiffImageDesc) == 32u,
                   "BineImageDiffImageDesc must be 32 bytes");

typedef struct BineImageDiffMetrics {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_abs_diff;
    uint32_t reserved;
    uint64_t differing_pixels;
    double differing_fraction;
    double mean_abs_error;
    double psnr;
    double ssim;
    double delta_e;
} BineImageDiffMetrics;

BINE_STATIC_ASSERT(sizeof(BineImageDiffMetrics) == 64u, "BineImageDiffMetrics must be 64 bytes");

typedef struct BineCapHeaderDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t version;
    uint32_t record_count;
    uint64_t payload_size;
    uint64_t payload_hash;
} BineCapHeaderDesc;

BINE_STATIC_ASSERT(sizeof(BineCapHeaderDesc) == 32u, "BineCapHeaderDesc must be 32 bytes");

typedef struct BineCapColorFormatDesc {
    uint8_t data_format;
    uint8_t num_format;
    uint8_t num_conversion;
    uint8_t export_format;
} BineCapColorFormatDesc;

BINE_STATIC_ASSERT(sizeof(BineCapColorFormatDesc) == 4u,
                   "BineCapColorFormatDesc must be 4 bytes");

typedef struct BineCapDescriptorDesc {
    uint8_t kind;
    uint8_t dword_count;
    uint16_t reserved;
    uint32_t reg;
    uint32_t dwords[8];
} BineCapDescriptorDesc;

BINE_STATIC_ASSERT(sizeof(BineCapDescriptorDesc) == 40u,
                   "BineCapDescriptorDesc must be 40 bytes");

typedef struct BineCapConstSliceDesc {
    uint32_t slot;
    uint32_t offset;
    BINE_PTR_FIELD(const uint8_t *, bytes);
    uint64_t byte_count;
} BineCapConstSliceDesc;

BINE_STATIC_ASSERT(sizeof(BineCapConstSliceDesc) == 24u,
                   "BineCapConstSliceDesc must be 24 bytes");

typedef struct BineCapRecordDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t hash;
    uint8_t stage;
    uint8_t user_data_vertex;
    uint16_t reserved;
    uint32_t subgroup_size;
    uint32_t user_data_mask;
    BineCapColorFormatDesc color_formats[8];
    uint32_t code_dword_count;
    BINE_PTR_FIELD(const uint32_t *, code_dwords);
    uint32_t user_data_count;
    uint32_t descriptor_count;
    BINE_PTR_FIELD(const uint32_t *, user_data_dwords);
    BINE_PTR_FIELD(const BineCapDescriptorDesc *, descriptors);
    uint32_t constant_slice_count;
    uint32_t reserved2;
    BINE_PTR_FIELD(const BineCapConstSliceDesc *, constant_slices);
} BineCapRecordDesc;

BINE_STATIC_ASSERT(sizeof(BineCapRecordDesc) == 112u, "BineCapRecordDesc must be 112 bytes");

typedef struct BineTraceHeaderDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t version;
    uint32_t section_count;
    uint64_t payload_size;
    uint64_t payload_hash;
} BineTraceHeaderDesc;

BINE_STATIC_ASSERT(sizeof(BineTraceHeaderDesc) == 32u, "BineTraceHeaderDesc must be 32 bytes");

typedef struct BineTraceSwitchDesc {
    BINE_PTR_FIELD(const char *, name);
    BINE_PTR_FIELD(const char *, value);
} BineTraceSwitchDesc;

BINE_STATIC_ASSERT(sizeof(BineTraceSwitchDesc) == 16u, "BineTraceSwitchDesc must be 16 bytes");

typedef struct BineTraceEnvDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint32_t switch_count;
    BINE_PTR_FIELD(const char *, gpu_name);
    BINE_PTR_FIELD(const char *, bine_version);
    BINE_PTR_FIELD(const char *, git_hash);
    BINE_PTR_FIELD(const BineTraceSwitchDesc *, switches);
} BineTraceEnvDesc;

BINE_STATIC_ASSERT(sizeof(BineTraceEnvDesc) == 56u, "BineTraceEnvDesc must be 56 bytes");

typedef struct BineTraceFrameDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t frame_number;
    uint64_t fps_x100;
    uint64_t draws;
    uint64_t v2_draws;
    uint64_t stage_a_us_x100;
    uint64_t stage_b_us_x100;
    uint64_t vram_used_mb;
    uint64_t ring_submits;
    uint64_t ring_waits;
    uint64_t gpu_waits;
} BineTraceFrameDesc;

BINE_STATIC_ASSERT(sizeof(BineTraceFrameDesc) == 88u, "BineTraceFrameDesc must be 88 bytes");

typedef struct BineTraceRefImageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const char *, name);
    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint32_t reserved;
    uint64_t pixel_hash;
    BINE_PTR_FIELD(const uint8_t *, pixels);
    uint64_t pixel_byte_count;
} BineTraceRefImageDesc;

BINE_STATIC_ASSERT(sizeof(BineTraceRefImageDesc) == 56u,
                   "BineTraceRefImageDesc must be 56 bytes");

typedef struct BineTraceFileDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const BineTraceEnvDesc *, environment);
    BINE_PTR_FIELD(const BineTraceFrameDesc *, frame);
    uint32_t shader_record_count;
    uint32_t image_count;
    BINE_PTR_FIELD(const BineCapRecordDesc *, shader_records);
    BINE_PTR_FIELD(const BineTraceRefImageDesc *, images);
} BineTraceFileDesc;

BINE_STATIC_ASSERT(sizeof(BineTraceFileDesc) == 48u, "BineTraceFileDesc must be 48 bytes");

/* --------------------------------------------------------------------------------------------- */
/* Top-level versioned C99 API dispatch table exported by `libbine_core.so`                      */
/* --------------------------------------------------------------------------------------------- */

typedef int32_t (*BineGpuUpscale_DlssQualityForScaleFn)(float scale);
typedef int32_t (*BineGpuUpscale_DlssIsLoadedFn)(void);
typedef int32_t (*BineGpuUpscale_DlssIsAvailableFn)(void);
typedef int32_t (*BineGpuUpscale_DlssFrameGenMaxCountFn)(void);
typedef const char * (*BineGpuUpscale_DlssGetProblemFn)(void);
typedef const char * (*BineGpuUpscale_DlssGetFrameGenProblemFn)(void);
typedef uint32_t (*BineGpuUpscale_DlssQueryInstanceExtensionsFn)(const char **out_names, uint32_t max_names);
typedef uint32_t (*BineGpuUpscale_DlssQueryDeviceExtensionsFn)(BineGpuVkInstance instance, BineGpuVkPhysicalDevice physical, const char **out_names, uint32_t max_names);
typedef void (*BineGpuUpscale_DlssInitializeFn)(BineGpuVkInstance instance, BineGpuVkPhysicalDevice physical, BineGpuVkDevice device, BineGpuPFN_vkGetInstanceProcAddr gipa, BineGpuPFN_vkGetDeviceProcAddr gdpa);
typedef void (*BineGpuUpscale_DlssDisableFn)(const char *reason);
typedef void (*BineGpuUpscale_DlssShutdownFn)(void);
typedef int32_t (*BineGpuUpscale_DlssHasFeatureFn)(const BineDlssFeatureDesc *desc);
typedef int32_t (*BineGpuUpscale_DlssCreateFeatureFn)(BineGpuVkCommandBuffer cmdbuf, const BineDlssFeatureDesc *desc);
typedef int32_t (*BineGpuUpscale_DlssEvaluateFn)(BineGpuVkCommandBuffer cmdbuf, const BineDlssEvalDesc *eval_desc);
typedef void (*BineGpuUpscale_DlssReleaseFeatureFn)(void);
typedef int32_t (*BineGpuUpscale_DlssHasFrameGenFn)(const BineDlssFrameGenDesc *desc);
typedef int32_t (*BineGpuUpscale_DlssCreateFrameGenFn)(BineGpuVkCommandBuffer cmdbuf, const BineDlssFrameGenDesc *desc);
typedef int32_t (*BineGpuUpscale_DlssEvaluateFrameGenFn)(BineGpuVkCommandBuffer cmdbuf, const BineDlssFrameGenEvalDesc *eval_desc);
typedef void (*BineGpuUpscale_DlssReleaseFrameGenFn)(void);
typedef uint32_t (*BineGpuUpscale_Fsr411AvailableModelsFn)(const BineFsr411Config *cfg);
typedef BineFsr411Handle (*BineGpuUpscale_Fsr411CreateFn)(BineGpuVkPhysicalDevice physical, BineGpuVkDevice device, const BineFsr411Config *cfg);
typedef void (*BineGpuUpscale_Fsr411DestroyFn)(BineFsr411Handle handle);
typedef int32_t (*BineGpuUpscale_Fsr411BuildFn)(BineFsr411Handle handle, int32_t ultra_performance, uint32_t output_width, uint32_t output_height);
typedef int32_t (*BineGpuUpscale_Fsr411MatchesFn)(const BineFsr411Opaque *handle, int32_t ultra_performance, uint32_t output_width, uint32_t output_height);
typedef int32_t (*BineGpuUpscale_Fsr411RecordFn)(BineFsr411Handle handle, const BineFsr411FrameDesc *frame);
typedef const char * (*BineGpuUpscale_Fsr411GetErrorFn)(const BineFsr411Opaque *handle);
typedef const char * (*BineGpuUpscale_Fsr411DescribeFn)(BineFsr411Handle handle);
typedef const char * (*BineGpuUpscale_Fsr411ModelNameFn)(const BineFsr411Opaque *handle);
typedef BineGpuVkImageView (*BineGpuUpscale_Fsr411MlsrOutputViewFn)(const BineFsr411Opaque *handle);
typedef BineFsr4Handle (*BineGpuUpscale_Fsr4CreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops, const char *fsr411_assets_dir);
typedef void (*BineGpuUpscale_Fsr4DestroyFn)(BineFsr4Handle handle);
typedef int32_t (*BineGpuUpscale_Fsr4PrepareFn)(BineFsr4Handle handle, int32_t provider_kind, int32_t fsr4_model, int32_t auto_exposure, int32_t preset, uint32_t output_width, uint32_t output_height);
typedef int32_t (*BineGpuUpscale_Fsr4RecordFn)(BineFsr4Handle handle, const BineFsr4FrameDesc *frame);
typedef void (*BineGpuUpscale_Fsr4ResetFn)(BineFsr4Handle handle);
typedef const char * (*BineGpuUpscale_Fsr4GetProblemFn)(const BineFsr4Opaque *handle);
typedef int32_t (*BineGpuUpscale_Fsr4IsFatalFn)(const BineFsr4Opaque *handle);
typedef int32_t (*BineGpuUpscale_Fsr4IsAmdAvailableFn)(const BineFsr4Opaque *handle);
typedef BineGpuVkImageView (*BineGpuUpscale_Fsr4MlsrOutputViewFn)(const BineFsr4Opaque *handle);
typedef int32_t (*BineGpuUpscale_Fsr4GetStatusFn)(const BineFsr4Opaque *handle, BineFsr4StatusOut *out_status);
typedef BineFsrAmdHandle (*BineGpuUpscale_FsrAmdCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_FsrAmdDestroyFn)(BineFsrAmdHandle handle);
typedef int32_t (*BineGpuUpscale_FsrAmdAvailableFn)(const BineFsrAmdOpaque *handle);
typedef int32_t (*BineGpuUpscale_FsrAmdPrepareFn)(BineFsrAmdHandle handle, uint32_t output_width, uint32_t output_height, int32_t auto_exposure);
typedef int32_t (*BineGpuUpscale_FsrAmdRecordFn)(BineFsrAmdHandle handle, const BineFsr4FrameDesc *frame, char *err_buf, size_t err_cap, int32_t *out_fatal);
typedef void (*BineGpuUpscale_FsrAmdResetFn)(BineFsrAmdHandle handle);
typedef BineFgAmdHandle (*BineGpuUpscale_FgAmdCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_FgAmdDestroyFn)(BineFgAmdHandle handle);
typedef int32_t (*BineGpuUpscale_FgAmdAvailableFn)(const BineFgAmdOpaque *handle);
typedef int32_t (*BineGpuUpscale_FgAmdReadyFn)(const BineFgAmdOpaque *handle);
typedef int32_t (*BineGpuUpscale_FgAmdEnsureFn)(BineFgAmdHandle handle, uint32_t render_w, uint32_t render_h, uint32_t out_w, uint32_t out_h, uint32_t vk_format, int32_t *out_created, char *err_buf, size_t err_cap);
typedef void (*BineGpuUpscale_FgAmdReleaseFn)(BineFgAmdHandle handle);
typedef int32_t (*BineGpuUpscale_FgAmdRecordFn)(BineFgAmdHandle handle, const BineFgAmdFrameDesc *frame, char *err_buf, size_t err_cap);
typedef void (*BineGpuUpscale_FfxShadersInstallFn)(void);
typedef int32_t (*BineGpuUpscale_FgProfileEnabledFn)(void);
typedef void (*BineGpuUpscale_FgProfileBeginFn)(BineVkInstanceHandle instance, BineGpuVkCommandBuffer cmdbuf);
typedef void (*BineGpuUpscale_FgProfileEndFn)(BineGpuVkCommandBuffer cmdbuf);
typedef BineSmaaHandle (*BineGpuUpscale_SmaaCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_SmaaDestroyFn)(BineSmaaHandle handle);
typedef int32_t (*BineGpuUpscale_SmaaRecordFn)(BineSmaaHandle handle, BineGpuVkImageView color_view, int32_t color_layout, uint32_t width, uint32_t height);
typedef BineGpuVkImage (*BineGpuUpscale_SmaaGetOutputFn)(const BineSmaaOpaque *handle);
typedef BineVbaoHandle (*BineGpuUpscale_VbaoCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_VbaoDestroyFn)(BineVbaoHandle handle);
typedef void (*BineGpuUpscale_VbaoRecordAoPassFn)(BineVbaoHandle handle, const BineVbaoAoPassDesc *desc);
typedef void (*BineGpuUpscale_VbaoRecordDebugViewFn)(BineVbaoHandle handle, const BineVbaoDebugViewDesc *desc);
typedef int32_t (*BineGpuUpscale_HintsEnabledFn)(void);
typedef int32_t (*BineGpuUpscale_HintsSmartMipBiasFn)(void);
typedef uint32_t (*BineGpuUpscale_HintsClassifySceneDrawFn)(const BineUpscaleStageHints *vs_hints, const BineUpscaleStageHints *fs_hints, const BineUpscaleDrawStateDesc *draw_state);
typedef void (*BineGpuUpscale_HintsNoteDrawFn)(const BineUpscaleStageHints *vs_hints, const BineUpscaleStageHints *fs_hints);
typedef void (*BineGpuUpscale_HintsNoteSamplerFn)(int32_t biased);
typedef int32_t (*BineGpuUpscale_V2CameraGetModeFn)(void);
typedef uint32_t (*BineGpuUpscale_V2CameraBytesFn)(uint8_t camera_layout);
typedef int32_t (*BineGpuUpscale_V2CameraFromViewAndProjFn)(const float *view_12, const float *proj_16, BineCameraPoseDesc *out_pose);
typedef int32_t (*BineGpuUpscale_V2CameraFromViewProjFn)(const float *view_proj_16, BineCameraPoseDesc *out_pose);
typedef float (*BineGpuUpscale_V2CameraMaxReprojectionErrorFn)(const BineCameraPoseDesc *a_cur, const BineCameraPoseDesc *a_prev, const BineCameraPoseDesc *b_cur, const BineCameraPoseDesc *b_prev, float width, float height);
typedef void (*BineGpuUpscale_V2CameraSetWorldFn)(const float position_3[3], const float forward_3[3]);
typedef void (*BineGpuUpscale_V2CameraClearWorldFn)(void);
typedef int32_t (*BineGpuUpscale_V2CameraGetWorldFn)(float out_position_3[3], float out_forward_3[3]);
typedef BineCameraMotionHandle (*BineGpuUpscale_CameraMotionCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_CameraMotionDestroyFn)(BineCameraMotionHandle handle);
typedef int32_t (*BineGpuUpscale_CameraMotionDebugOverlayEnabledFn)(const BineCameraMotionOpaque *handle);
typedef int32_t (*BineGpuUpscale_CameraMotionEnabledFn)(const BineCameraMotionOpaque *handle);
typedef void (*BineGpuUpscale_CameraMotionRecordFn)(BineCameraMotionHandle handle, const BineCameraMotionRecordDesc *record_desc, const BineCameraPoseDesc *current_pose, const BineCameraPoseDesc *previous_pose, const float jitter[2], const float prev_jitter[2]);
typedef void (*BineGpuUpscale_CameraMotionRecordOverlayFn)(BineCameraMotionHandle handle, const BineCameraOverlayDesc *overlay, const BineCameraPoseDesc *current_pose, const BineCameraPoseDesc *previous_pose, const float jitter[2], const float prev_jitter[2]);
typedef BineObjectMotionHandle (*BineGpuUpscale_ObjectMotionCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops, const BineObjectMotionConfig *cfg, uint64_t *out_params_bda, uint64_t *out_positions_bda);
typedef void (*BineGpuUpscale_ObjectMotionDestroyFn)(BineObjectMotionHandle handle);
typedef int32_t (*BineGpuUpscale_ObjectMotionEnabledFn)(const BineObjectMotionOpaque *handle);
typedef int32_t (*BineGpuUpscale_ObjectMotionTracingFn)(const BineObjectMotionOpaque *handle);
typedef void (*BineGpuUpscale_ObjectMotionOnFrameStartFn)(BineObjectMotionHandle handle, int32_t active, int32_t stats_enabled);
typedef void (*BineGpuUpscale_ObjectMotionInvalidateHistoryFn)(BineObjectMotionHandle handle);
typedef uint32_t (*BineGpuUpscale_ObjectMotionPrepareDrawFn)(BineObjectMotionHandle handle, const BineObjectMotionDrawDesc *draw, int32_t disabled_toggle);
typedef uint32_t (*BineGpuUpscale_ObjectMotionPrepareInstancedDrawFn)(BineObjectMotionHandle handle, const BineObjectMotionDrawDesc *draw, const uint64_t *instance_hashes, uint32_t instance_count, int32_t static_world, int32_t disabled_toggle);
typedef int32_t (*BineGpuUpscale_ObjectMotionMovingFn)(BineObjectMotionHandle handle, uint64_t vs_hash, uint64_t vertex_binding_hash, uint32_t num_indices, uint32_t first_instance, uint64_t palette_hash, int32_t has_anchor, const float anchor_3[3]);
typedef int32_t (*BineGpuUpscale_ObjectMotionAcquireAttachmentFn)(BineObjectMotionHandle handle, uint32_t width, uint32_t height, BineObjectMotionTargetOut *out_target);
typedef void (*BineGpuUpscale_ObjectMotionRestoreClearFn)(BineObjectMotionHandle handle, uint32_t width, uint32_t height);
typedef BineGpuVkImageView (*BineGpuUpscale_ObjectMotionPrepareReadFn)(BineObjectMotionHandle handle, uint32_t width, uint32_t height, int32_t *out_valid);
typedef BineGpuVkImageView (*BineGpuUpscale_ObjectMotionGetViewFn)(const BineObjectMotionOpaque *handle);
typedef BineGpuVkImage (*BineGpuUpscale_ObjectMotionGetImageFn)(const BineObjectMotionOpaque *handle, uint32_t width, uint32_t height);
typedef BineSceneTargetsHandle (*BineGpuUpscale_SceneTargetsCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_SceneTargetsDestroyFn)(BineSceneTargetsHandle handle);
typedef int32_t (*BineGpuUpscale_SceneTargetsDepthProxiesFn)(const BineSceneTargetsOpaque *handle);
typedef int32_t (*BineGpuUpscale_SceneTargetsIsBlittableFn)(const BineSceneTargetsOpaque *handle, uint32_t vk_format);
typedef int32_t (*BineGpuUpscale_SceneTargetsIsShaderResampledFn)(const BineSceneTargetsOpaque *handle, const BineSceneNativeImageDesc *native_desc);
typedef void (*BineGpuUpscale_SceneTargetsSetNativeFn)(BineSceneTargetsHandle handle, uint32_t native_w, uint32_t native_h);
typedef int32_t (*BineGpuUpscale_SceneTargetsSetSizeFn)(BineSceneTargetsHandle handle, uint32_t next_w, uint32_t next_h);
typedef void (*BineGpuUpscale_SceneTargetsGetStateFn)(const BineSceneTargetsOpaque *handle, uint32_t *out_size_w, uint32_t *out_size_h, uint32_t *out_native_w, uint32_t *out_native_h, uint64_t *out_generation);
typedef int32_t (*BineGpuUpscale_SceneTargetsTracksFn)(const BineSceneTargetsOpaque *handle, uint64_t uid);
typedef int32_t (*BineGpuUpscale_SceneTargetsProxyCurrentFn)(const BineSceneTargetsOpaque *handle, uint64_t uid, uint32_t level, uint32_t levels, int32_t is_depth, int32_t allow_depth_proxies);
typedef int32_t (*BineGpuUpscale_SceneTargetsIsDirtyFn)(const BineSceneTargetsOpaque *handle, uint64_t uid, uint32_t level);
typedef int32_t (*BineGpuUpscale_SceneTargetsAttachmentFn)(BineSceneTargetsHandle handle, const BineSceneNativeImageDesc *native_desc, uint32_t proxy_w, uint32_t proxy_h, const BineSceneViewDesc *view_desc, int32_t *out_needs_native_fill, BineSceneTargetOut *out_target);
typedef int32_t (*BineGpuUpscale_SceneTargetsReadFn)(BineSceneTargetsHandle handle, const BineSceneNativeImageDesc *native_desc, uint32_t proxy_w, uint32_t proxy_h, const BineSceneViewDesc *view_desc, uint64_t dst_stages, uint64_t dst_access, int32_t *out_needs_native_fill, BineSceneTargetOut *out_target);
typedef int32_t (*BineGpuUpscale_SceneTargetsSampleProxyFn)(BineSceneTargetsHandle handle, const BineSceneNativeImageDesc *native_desc, const BineSceneViewDesc *view_desc, int32_t allow_depth_proxies, BineSceneTargetOut *out_target);
typedef int32_t (*BineGpuUpscale_SceneTargetsPrepareSampleFn)(BineSceneTargetsHandle handle, const BineSceneNativeImageDesc *native_desc, uint32_t level);
typedef void (*BineGpuUpscale_SceneTargetsRecordCopyFn)(BineSceneTargetsHandle handle, const BineSceneNativeImageDesc *native_desc, uint32_t level, int32_t to_native);
typedef void (*BineGpuUpscale_SceneTargetsNoteNativeWriteFn)(BineSceneTargetsHandle handle, uint64_t uid, uint32_t level);
typedef void (*BineGpuUpscale_SceneTargetsBeginClearFn)(BineSceneTargetsHandle handle, uint64_t uid, uint32_t base_level, uint32_t level_count);
typedef void (*BineGpuUpscale_SceneTargetsEndClearFn)(BineSceneTargetsHandle handle, uint64_t uid, uint32_t base_level, uint32_t level_count, const float clear_rgba[4]);
typedef int32_t (*BineGpuUpscale_SceneTargetsCopyProxyFn)(BineSceneTargetsHandle handle, const BineSceneNativeImageDesc *src_desc, const BineSceneNativeImageDesc *dst_desc, uint32_t dst_proxy_w, uint32_t dst_proxy_h, int32_t debug_log);
typedef uint32_t (*BineGpuUpscale_SceneTargetsListTrackedUidsFn)(const BineSceneTargetsOpaque *handle, uint64_t *out_uids, uint32_t max_uids);
typedef void (*BineGpuUpscale_SceneTargetsEvictUidsFn)(BineSceneTargetsHandle handle, const uint64_t *dead_uids, uint32_t dead_count);
typedef BineFrameGenHandle (*BineGpuUpscale_FrameGenCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops);
typedef void (*BineGpuUpscale_FrameGenDestroyFn)(BineFrameGenHandle handle);
typedef int32_t (*BineGpuUpscale_FrameGenWantedFn)(const BineFrameGenOpaque *handle);
typedef int32_t (*BineGpuUpscale_FrameGenProviderFn)(const BineFrameGenOpaque *handle);
typedef uint32_t (*BineGpuUpscale_FrameGenWantedCountFn)(const BineFrameGenOpaque *handle);
typedef int32_t (*BineGpuUpscale_FrameGenIsAsyncFn)(const BineFrameGenOpaque *handle);
typedef int32_t (*BineGpuUpscale_FrameGenSyncSettingsFn)(BineFrameGenHandle handle, int32_t chosen_provider, int32_t multiplier, BineFrameGenStatusOut *out_status);
typedef void (*BineGpuUpscale_FrameGenCaptureSceneFn)(BineFrameGenHandle handle, const BineFrameGenSceneDesc *scene_desc);
typedef void (*BineGpuUpscale_FrameGenCaptureHudlessFn)(BineFrameGenHandle handle, BineGpuVkImage color_image);
typedef void (*BineGpuUpscale_FrameGenInterpolateFn)(BineFrameGenHandle handle, BineGpuVkImage color_image, uint64_t display_id, int32_t hudless_disabled_toggle);
typedef uint32_t (*BineGpuUpscale_FrameGenTakeOutputsFn)(BineFrameGenHandle handle, uint64_t display_id, BineFrameGenOutputDesc *out_frames, uint32_t max_frames);
typedef void (*BineGpuUpscale_FrameGenNoteDisplayLutFn)(BineFrameGenHandle handle, BineGpuVkImageView lut_view, BineGpuVkSampler lut_sampler, int32_t lut_layout);
typedef void (*BineGpuUpscale_FrameGenApplyDisplayLutFn)(BineFrameGenHandle handle, const BineFrameGenOutputDesc *output);
typedef void (*BineGpuUpscale_FrameGenRecordDisplayLutFn)(BineFrameGenHandle handle, BineGpuVkCommandBuffer cmdbuf, const BineFrameGenOutputDesc *output);
typedef void (*BineGpuUpscale_FrameGenReleaseOutputFn)(BineFrameGenHandle handle, uint32_t target, uint64_t frame, BineGpuVkSemaphore semaphore, uint64_t value);
typedef BineUpscalerHandle (*BineGpuUpscale_UpscalerCreateFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops, BineCameraMotionHandle camera_motion, BineFrameGenHandle frame_gen, const BineUpscalerConfig *cfg);
typedef void (*BineGpuUpscale_UpscalerDestroyFn)(BineUpscalerHandle handle);
typedef void (*BineGpuUpscale_UpscalerSyncParamsFn)(BineUpscalerHandle handle, const BineUpscalerRuntimeParams *params, int32_t reset_fsr4);
typedef void (*BineGpuUpscale_UpscalerNoteResetFn)(BineUpscalerHandle handle, uint32_t why);
typedef int32_t (*BineGpuUpscale_UpscalerHasFailedFn)(const BineUpscalerOpaque *handle);
typedef int32_t (*BineGpuUpscale_UpscalerConsumeDispatchFailedFn)(BineUpscalerHandle handle);
typedef int32_t (*BineGpuUpscale_UpscalerDepthBlitSupportedFn)(const BineUpscalerOpaque *handle);
typedef int32_t (*BineGpuUpscale_UpscalerIsAmdAvailableFn)(const BineUpscalerOpaque *handle);
typedef int32_t (*BineGpuUpscale_UpscalerGetStatusFn)(const BineUpscalerOpaque *handle, BineUpscalerStatusOut *out_status);
typedef BineGpuVkImageView (*BineGpuUpscale_UpscalerCachedViewFn)(BineUpscalerHandle handle, BineGpuVkImage image, uint64_t uid, uint32_t vk_format, uint32_t aspect);
typedef int32_t (*BineGpuUpscale_UpscalerRecordOpaqueSnapshotFn)(BineUpscalerHandle handle, uint32_t render_w, uint32_t render_h, uint32_t out_w, uint32_t out_h, int32_t hdr, BineGpuVkImage source_image, int32_t source_layout);
typedef int32_t (*BineGpuUpscale_UpscalerRecordSceneCompositeFn)(BineUpscalerHandle handle, uint32_t render_w, uint32_t render_h, BineGpuVkImage color_image, BineGpuVkImageView proxy_view);
typedef int32_t (*BineGpuUpscale_UpscalerRunHdrFn)(BineUpscalerHandle handle, const BineUpscalerHdrRunDesc *desc, const BineCameraPoseDesc *cur_cam, const BineCameraPoseDesc *prev_cam, const float jitter[2], const float prev_jitter[2], int32_t camera_cut);
typedef int32_t (*BineGpuUpscale_UpscalerRunScaledFn)(BineUpscalerHandle handle, const BineUpscalerScaledRunDesc *desc, const BineCameraPoseDesc *cur_cam, const BineCameraPoseDesc *prev_cam, const float jitter[2], const float prev_jitter[2], int32_t camera_cut, BineGpuVkImage *out_ui_image);
typedef void (*BineGpuUpscale_UpscalerRunUiOnlyFn)(BineUpscalerHandle handle, const BineUpscalerUiOnlyDesc *desc);
typedef void (*BineGpuUpscale_UpscalerPrepareUiDepthFn)(BineUpscalerHandle handle, uint32_t ui_w, uint32_t ui_h, uint32_t ui_color_fmt, uint32_t ui_depth_fmt, const BineUpscaleImageDesc *depth_src);
typedef BineGpuVkImage (*BineGpuUpscale_UpscalerRunSmaaFn)(BineUpscalerHandle handle, BineGpuVkImageView view, int32_t layout, uint32_t width, uint32_t height);
typedef BineGpuVkImageView (*BineGpuUpscale_UpscalerAcquireUiColorViewFn)(BineUpscalerHandle handle, uint32_t view_format, const uint32_t swizzle_4[4], int32_t for_sampled, BineGpuVkImage *out_ui_image);
typedef BineGpuVkImageView (*BineGpuUpscale_UpscalerGetUiDepthViewFn)(const BineUpscalerOpaque *handle);
typedef BineGpuVkImageView (*BineGpuUpscale_UpscalerAcquireDisplayViewFn)(BineUpscalerHandle handle, uint64_t display_addr, uint32_t image_format, uint32_t view_format, uint32_t ui_w, uint32_t ui_h, int32_t redirect_active);
typedef int32_t (*BineGpuUpscale_UpscalerGetDisplayOverrideFn)(BineUpscalerHandle handle, uint64_t display_addr, BineGpuVkImage *out_image, uint32_t *out_format, uint32_t *out_w, uint32_t *out_h);
typedef int32_t (*BineGpuUpscale_RenderdocIsAvailableFn)(void);
typedef void (*BineGpuUpscale_RenderdocTriggerCaptureFn)(void);
typedef int32_t (*BineGpuUpscale_RenderdocStartFrameCaptureFn)(BineGpuVkInstance vk_instance, void *native_window);
typedef int32_t (*BineGpuUpscale_RenderdocEndFrameCaptureFn)(BineGpuVkInstance vk_instance, void *native_window);
typedef int32_t (*BineGpuUpscale_RenderdocIsCapturingFn)(void);
typedef void (*BineGpuUpscale_RenderdocSetCaptureFilePathTemplateFn)(const char *path_template);
typedef void (*BineGpuUpscale_RenderdocSetCaptureTitleFn)(const char *title);
typedef int32_t (*BineGpuUpscale_DumperPollTriggerFrameFn)(uint64_t gpu_frame_number);
typedef void (*BineGpuUpscale_DumperDumpImagesFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops, BineGpuVkCommandBuffer cmdbuf, int32_t frame_index, const BineDumpImageDesc *images, uint32_t image_count);
typedef void (*BineGpuUpscale_DumperDumpFinalIfDueFn)(BineVkInstanceHandle instance, const BineUpscaleSyncOps *sync_ops, BineGpuVkCommandBuffer cmdbuf, BineGpuVkImage image, uint32_t width, uint32_t height, uint32_t vk_format, uint64_t gpu_frame_number);
typedef void (*BineGpuUpscale_CaptureFreeBufferFn)(void *buffer);
typedef int32_t (*BineGpuUpscale_ImageDiffCompareFn)(const BineImageDiffImageDesc *candidate, const BineImageDiffImageDesc *reference, BineImageDiffMetrics *out_metrics, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_ImageDiffBuildMapFn)(const BineImageDiffImageDesc *candidate, const BineImageDiffImageDesc *reference, uint8_t *out_rgba, size_t out_cap);
typedef int32_t (*BineGpuUpscale_ImageDiffLoadFileFn)(const char *path, int32_t file_kind, uint32_t *out_width, uint32_t *out_height, uint8_t **out_rgba, uint64_t *out_rgba_size, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_ImageDiffSaveFileFn)(const char *path, int32_t file_kind, const BineImageDiffImageDesc *image, char *err_buf, size_t err_cap);
typedef const char * (*BineGpuUpscale_BinecapStageNameFn)(uint8_t stage);
typedef int32_t (*BineGpuUpscale_BinecapParseStageFn)(const char *text, size_t text_len, uint8_t *out_stage);
typedef int32_t (*BineGpuUpscale_BinecapReadHeaderFn)(const uint8_t *data, size_t data_size, BineCapHeaderDesc *out_hdr, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_BinecapSerializeFn)(const BineCapRecordDesc *records, uint32_t record_count, uint8_t **out_bytes, uint64_t *out_size, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_BinecapSaveFn)(const char *path, const BineCapRecordDesc *records, uint32_t record_count, char *err_buf, size_t err_cap);
typedef BineCapDecodedHandle (*BineGpuUpscale_BinecapDeserializeFn)(const uint8_t *data, size_t data_size, char *err_buf, size_t err_cap);
typedef BineCapDecodedHandle (*BineGpuUpscale_BinecapLoadFn)(const char *path, char *err_buf, size_t err_cap);
typedef uint32_t (*BineGpuUpscale_BinecapDecodedCountFn)(const BineCapDecodedOpaque *decoded);
typedef int32_t (*BineGpuUpscale_BinecapDecodedGetRecordFn)(const BineCapDecodedOpaque *decoded, uint32_t index, BineCapRecordDesc *out_record);
typedef void (*BineGpuUpscale_BinecapDecodedDestroyFn)(BineCapDecodedHandle decoded);
typedef uint64_t (*BineGpuUpscale_BtracePixelHashFn)(const uint8_t *rgba, size_t byte_size);
typedef int32_t (*BineGpuUpscale_BtraceReadHeaderFn)(const uint8_t *data, size_t data_size, BineTraceHeaderDesc *out_hdr, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_BtraceSerializeFn)(const BineTraceFileDesc *file_desc, uint8_t **out_bytes, uint64_t *out_size, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_BtraceSaveFn)(const char *path, const BineTraceFileDesc *file_desc, char *err_buf, size_t err_cap);
typedef BineTraceDecodedHandle (*BineGpuUpscale_BtraceDeserializeFn)(const uint8_t *data, size_t data_size, char *err_buf, size_t err_cap);
typedef BineTraceDecodedHandle (*BineGpuUpscale_BtraceLoadFn)(const char *path, char *err_buf, size_t err_cap);
typedef int32_t (*BineGpuUpscale_BtraceDecodedGetViewFn)(const BineTraceDecodedOpaque *decoded, BineTraceFileDesc *out_desc);
typedef void (*BineGpuUpscale_BtraceDecodedDestroyFn)(BineTraceDecodedHandle decoded);

typedef struct BineGpuUpscaleApi {
    uint32_t struct_size;
    uint32_t abi_version;

    /* --- DLSS Super Resolution & Frame Generation bridge (`vk_dlss`, `dlss_bridge`) ---------- */
    BINE_PTR_FIELD(BineGpuUpscale_DlssQualityForScaleFn, dlss_quality_for_scale);
    BINE_PTR_FIELD(BineGpuUpscale_DlssIsLoadedFn, dlss_is_loaded);
    BINE_PTR_FIELD(BineGpuUpscale_DlssIsAvailableFn, dlss_is_available);
    BINE_PTR_FIELD(BineGpuUpscale_DlssFrameGenMaxCountFn, dlss_frame_gen_max_count);
    BINE_PTR_FIELD(BineGpuUpscale_DlssGetProblemFn, dlss_get_problem);
    BINE_PTR_FIELD(BineGpuUpscale_DlssGetFrameGenProblemFn, dlss_get_frame_gen_problem);
    BINE_PTR_FIELD(BineGpuUpscale_DlssQueryInstanceExtensionsFn, dlss_query_instance_extensions);
    BINE_PTR_FIELD(BineGpuUpscale_DlssQueryDeviceExtensionsFn, dlss_query_device_extensions);
    BINE_PTR_FIELD(BineGpuUpscale_DlssInitializeFn, dlss_initialize);
    BINE_PTR_FIELD(BineGpuUpscale_DlssDisableFn, dlss_disable);
    BINE_PTR_FIELD(BineGpuUpscale_DlssShutdownFn, dlss_shutdown);
    BINE_PTR_FIELD(BineGpuUpscale_DlssHasFeatureFn, dlss_has_feature);
    BINE_PTR_FIELD(BineGpuUpscale_DlssCreateFeatureFn, dlss_create_feature);
    BINE_PTR_FIELD(BineGpuUpscale_DlssEvaluateFn, dlss_evaluate);
    BINE_PTR_FIELD(BineGpuUpscale_DlssReleaseFeatureFn, dlss_release_feature);
    BINE_PTR_FIELD(BineGpuUpscale_DlssHasFrameGenFn, dlss_has_frame_gen);
    BINE_PTR_FIELD(BineGpuUpscale_DlssCreateFrameGenFn, dlss_create_frame_gen);
    BINE_PTR_FIELD(BineGpuUpscale_DlssEvaluateFrameGenFn, dlss_evaluate_frame_gen);
    BINE_PTR_FIELD(BineGpuUpscale_DlssReleaseFrameGenFn, dlss_release_frame_gen);

    /* --- FSR 4.1.1 standalone Vulkan replay (`fsr411`) --------------------------------------- */
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411AvailableModelsFn, fsr411_available_models);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411CreateFn, fsr411_create);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411DestroyFn, fsr411_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411BuildFn, fsr411_build);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411MatchesFn, fsr411_matches);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411RecordFn, fsr411_record);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411GetErrorFn, fsr411_get_error);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411DescribeFn, fsr411_describe);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411ModelNameFn, fsr411_model_name);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr411MlsrOutputViewFn, fsr411_mlsr_output_view);

    /* --- Unified FSR 4 v07 / 4.1.1 / AMD SDK 2.4 upscaler & FG (`vk_fsr4`, `vk_fsr_amd`) ----- */
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4CreateFn, fsr4_create);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4DestroyFn, fsr4_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4PrepareFn, fsr4_prepare);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4RecordFn, fsr4_record);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4ResetFn, fsr4_reset);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4GetProblemFn, fsr4_get_problem);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4IsFatalFn, fsr4_is_fatal);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4IsAmdAvailableFn, fsr4_is_amd_available);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4MlsrOutputViewFn, fsr4_mlsr_output_view);
    BINE_PTR_FIELD(BineGpuUpscale_Fsr4GetStatusFn, fsr4_get_status);

    BINE_PTR_FIELD(BineGpuUpscale_FsrAmdCreateFn, fsr_amd_create);
    BINE_PTR_FIELD(BineGpuUpscale_FsrAmdDestroyFn, fsr_amd_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_FsrAmdAvailableFn, fsr_amd_available);
    BINE_PTR_FIELD(BineGpuUpscale_FsrAmdPrepareFn, fsr_amd_prepare);
    BINE_PTR_FIELD(BineGpuUpscale_FsrAmdRecordFn, fsr_amd_record);
    BINE_PTR_FIELD(BineGpuUpscale_FsrAmdResetFn, fsr_amd_reset);

    BINE_PTR_FIELD(BineGpuUpscale_FgAmdCreateFn, fg_amd_create);
    BINE_PTR_FIELD(BineGpuUpscale_FgAmdDestroyFn, fg_amd_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_FgAmdAvailableFn, fg_amd_available);
    BINE_PTR_FIELD(BineGpuUpscale_FgAmdReadyFn, fg_amd_ready);
    BINE_PTR_FIELD(BineGpuUpscale_FgAmdEnsureFn, fg_amd_ensure);
    BINE_PTR_FIELD(BineGpuUpscale_FgAmdReleaseFn, fg_amd_release);
    BINE_PTR_FIELD(BineGpuUpscale_FgAmdRecordFn, fg_amd_record);

    /* --- FFX shader overrides & FG GPU timestamp profiler (`ffx_shaders`, `fg_profile`) ------ */
    BINE_PTR_FIELD(BineGpuUpscale_FfxShadersInstallFn, ffx_shaders_install);
    BINE_PTR_FIELD(BineGpuUpscale_FgProfileEnabledFn, fg_profile_enabled);
    BINE_PTR_FIELD(BineGpuUpscale_FgProfileBeginFn, fg_profile_begin);
    BINE_PTR_FIELD(BineGpuUpscale_FgProfileEndFn, fg_profile_end);

    /* --- SMAA 1x & GT-VBAO post-processing engines (`vk_smaa`, `vk_vbao`) -------------------- */
    BINE_PTR_FIELD(BineGpuUpscale_SmaaCreateFn, smaa_create);
    BINE_PTR_FIELD(BineGpuUpscale_SmaaDestroyFn, smaa_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_SmaaRecordFn, smaa_record);
    BINE_PTR_FIELD(BineGpuUpscale_SmaaGetOutputFn, smaa_get_output);

    BINE_PTR_FIELD(BineGpuUpscale_VbaoCreateFn, vbao_create);
    BINE_PTR_FIELD(BineGpuUpscale_VbaoDestroyFn, vbao_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_VbaoRecordAoPassFn, vbao_record_ao_pass);
    BINE_PTR_FIELD(BineGpuUpscale_VbaoRecordDebugViewFn, vbao_record_debug_view);

    /* --- Upscaler hints, V2 universal camera & CameraMotion (`vk_camera_motion`) ------------- */
    BINE_PTR_FIELD(BineGpuUpscale_HintsEnabledFn, hints_enabled);
    BINE_PTR_FIELD(BineGpuUpscale_HintsSmartMipBiasFn, hints_smart_mip_bias);
    BINE_PTR_FIELD(BineGpuUpscale_HintsClassifySceneDrawFn, hints_classify_scene_draw);
    BINE_PTR_FIELD(BineGpuUpscale_HintsNoteDrawFn, hints_note_draw);
    BINE_PTR_FIELD(BineGpuUpscale_HintsNoteSamplerFn, hints_note_sampler);

    BINE_PTR_FIELD(BineGpuUpscale_V2CameraGetModeFn, v2_camera_get_mode);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraBytesFn, v2_camera_bytes);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraFromViewAndProjFn, v2_camera_from_view_and_proj);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraFromViewProjFn, v2_camera_from_view_proj);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraMaxReprojectionErrorFn, v2_camera_max_reprojection_error);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraSetWorldFn, v2_camera_set_world);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraClearWorldFn, v2_camera_clear_world);
    BINE_PTR_FIELD(BineGpuUpscale_V2CameraGetWorldFn, v2_camera_get_world);

    BINE_PTR_FIELD(BineGpuUpscale_CameraMotionCreateFn, camera_motion_create);
    BINE_PTR_FIELD(BineGpuUpscale_CameraMotionDestroyFn, camera_motion_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_CameraMotionDebugOverlayEnabledFn, camera_motion_debug_overlay_enabled);
    BINE_PTR_FIELD(BineGpuUpscale_CameraMotionEnabledFn, camera_motion_enabled);
    BINE_PTR_FIELD(BineGpuUpscale_CameraMotionRecordFn, camera_motion_record);
    BINE_PTR_FIELD(BineGpuUpscale_CameraMotionRecordOverlayFn, camera_motion_record_overlay);

    /* --- ObjectMotion BDA ring & target pool (`vk_object_motion`) ---------------------------- */
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionCreateFn, object_motion_create);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionDestroyFn, object_motion_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionEnabledFn, object_motion_enabled);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionTracingFn, object_motion_tracing);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionOnFrameStartFn, object_motion_on_frame_start);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionInvalidateHistoryFn, object_motion_invalidate_history);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionPrepareDrawFn, object_motion_prepare_draw);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionPrepareInstancedDrawFn, object_motion_prepare_instanced_draw);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionMovingFn, object_motion_moving);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionAcquireAttachmentFn, object_motion_acquire_attachment);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionRestoreClearFn, object_motion_restore_clear);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionPrepareReadFn, object_motion_prepare_read);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionGetViewFn, object_motion_get_view);
    BINE_PTR_FIELD(BineGpuUpscale_ObjectMotionGetImageFn, object_motion_get_image);

    /* --- Neutral SceneTargets proxy pool & depth/stencil resampler (`vk_scene_resolution`) --- */
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsCreateFn, scene_targets_create);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsDestroyFn, scene_targets_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsDepthProxiesFn, scene_targets_depth_proxies);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsIsBlittableFn, scene_targets_is_blittable);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsIsShaderResampledFn, scene_targets_is_shader_resampled);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsSetNativeFn, scene_targets_set_native);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsSetSizeFn, scene_targets_set_size);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsGetStateFn, scene_targets_get_state);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsTracksFn, scene_targets_tracks);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsProxyCurrentFn, scene_targets_proxy_current);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsIsDirtyFn, scene_targets_is_dirty);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsAttachmentFn, scene_targets_attachment);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsReadFn, scene_targets_read);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsSampleProxyFn, scene_targets_sample_proxy);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsPrepareSampleFn, scene_targets_prepare_sample);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsRecordCopyFn, scene_targets_record_copy);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsNoteNativeWriteFn, scene_targets_note_native_write);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsBeginClearFn, scene_targets_begin_clear);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsEndClearFn, scene_targets_end_clear);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsCopyProxyFn, scene_targets_copy_proxy);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsListTrackedUidsFn, scene_targets_list_tracked_uids);
    BINE_PTR_FIELD(BineGpuUpscale_SceneTargetsEvictUidsFn, scene_targets_evict_uids);

    /* --- FrameGeneration multi-provider engine (`vk_frame_generation`) ----------------------- */
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenCreateFn, frame_gen_create);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenDestroyFn, frame_gen_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenWantedFn, frame_gen_wanted);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenProviderFn, frame_gen_provider);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenWantedCountFn, frame_gen_wanted_count);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenIsAsyncFn, frame_gen_is_async);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenSyncSettingsFn, frame_gen_sync_settings);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenCaptureSceneFn, frame_gen_capture_scene);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenCaptureHudlessFn, frame_gen_capture_hudless);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenInterpolateFn, frame_gen_interpolate);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenTakeOutputsFn, frame_gen_take_outputs);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenNoteDisplayLutFn, frame_gen_note_display_lut);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenApplyDisplayLutFn, frame_gen_apply_display_lut);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenRecordDisplayLutFn, frame_gen_record_display_lut);
    BINE_PTR_FIELD(BineGpuUpscale_FrameGenReleaseOutputFn, frame_gen_release_output);

    /* --- TemporalUpscaler pass & resource engine (`vk_temporal_upscaler`, `upscaler_*`) ------ */
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerCreateFn, upscaler_create);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerDestroyFn, upscaler_destroy);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerSyncParamsFn, upscaler_sync_params);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerNoteResetFn, upscaler_note_reset);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerHasFailedFn, upscaler_has_failed);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerConsumeDispatchFailedFn, upscaler_consume_dispatch_failed);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerDepthBlitSupportedFn, upscaler_depth_blit_supported);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerIsAmdAvailableFn, upscaler_is_amd_available);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerGetStatusFn, upscaler_get_status);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerCachedViewFn, upscaler_cached_view);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerRecordOpaqueSnapshotFn, upscaler_record_opaque_snapshot);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerRecordSceneCompositeFn, upscaler_record_scene_composite);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerRunHdrFn, upscaler_run_hdr);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerRunScaledFn, upscaler_run_scaled);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerRunUiOnlyFn, upscaler_run_ui_only);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerPrepareUiDepthFn, upscaler_prepare_ui_depth);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerRunSmaaFn, upscaler_run_smaa);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerAcquireUiColorViewFn, upscaler_acquire_ui_color_view);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerGetUiDepthViewFn, upscaler_get_ui_depth_view);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerAcquireDisplayViewFn, upscaler_acquire_display_view);
    BINE_PTR_FIELD(BineGpuUpscale_UpscalerGetDisplayOverrideFn, upscaler_get_display_override);

    /* --- Capture, RenderDoc, Frame Dumper, ImageDiff, .binecap & .btrace (`gpu/capture/`) ---- */
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocIsAvailableFn, renderdoc_is_available);
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocTriggerCaptureFn, renderdoc_trigger_capture);
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocStartFrameCaptureFn, renderdoc_start_frame_capture);
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocEndFrameCaptureFn, renderdoc_end_frame_capture);
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocIsCapturingFn, renderdoc_is_capturing);
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocSetCaptureFilePathTemplateFn, renderdoc_set_capture_file_path_template);
    BINE_PTR_FIELD(BineGpuUpscale_RenderdocSetCaptureTitleFn, renderdoc_set_capture_title);

    BINE_PTR_FIELD(BineGpuUpscale_DumperPollTriggerFrameFn, dumper_poll_trigger_frame);
    BINE_PTR_FIELD(BineGpuUpscale_DumperDumpImagesFn, dumper_dump_images);
    BINE_PTR_FIELD(BineGpuUpscale_DumperDumpFinalIfDueFn, dumper_dump_final_if_due);

    BINE_PTR_FIELD(BineGpuUpscale_CaptureFreeBufferFn, capture_free_buffer);
    BINE_PTR_FIELD(BineGpuUpscale_ImageDiffCompareFn, image_diff_compare);
    BINE_PTR_FIELD(BineGpuUpscale_ImageDiffBuildMapFn, image_diff_build_map);
    BINE_PTR_FIELD(BineGpuUpscale_ImageDiffLoadFileFn, image_diff_load_file);
    BINE_PTR_FIELD(BineGpuUpscale_ImageDiffSaveFileFn, image_diff_save_file);

    BINE_PTR_FIELD(BineGpuUpscale_BinecapStageNameFn, binecap_stage_name);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapParseStageFn, binecap_parse_stage);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapReadHeaderFn, binecap_read_header);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapSerializeFn, binecap_serialize);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapSaveFn, binecap_save);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapDeserializeFn, binecap_deserialize);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapLoadFn, binecap_load);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapDecodedCountFn, binecap_decoded_count);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapDecodedGetRecordFn, binecap_decoded_get_record);
    BINE_PTR_FIELD(BineGpuUpscale_BinecapDecodedDestroyFn, binecap_decoded_destroy);

    BINE_PTR_FIELD(BineGpuUpscale_BtracePixelHashFn, btrace_pixel_hash);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceReadHeaderFn, btrace_read_header);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceSerializeFn, btrace_serialize);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceSaveFn, btrace_save);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceDeserializeFn, btrace_deserialize);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceLoadFn, btrace_load);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceDecodedGetViewFn, btrace_decoded_get_view);
    BINE_PTR_FIELD(BineGpuUpscale_BtraceDecodedDestroyFn, btrace_decoded_destroy);
} BineGpuUpscaleApi;

BINE_STATIC_ASSERT(sizeof(BineGpuUpscaleApi) == 1512u,
                   "BineGpuUpscaleApi must be 1512 bytes on 32-bit and 64-bit targets");

typedef const BineGpuUpscaleApi *(*BineGpuUpscaleGetApiFn)(void);

/* Core export entrypoint implemented by `libbine_core.so` / `bine_core.dll`. */
BINE_API_EXPORT const BineGpuUpscaleApi *bine_gpu_upscale_get_api(void);

/* --------------------------------------------------------------------------------------------- */
/* Inline zero-initializers & ABI usability predicates (pure C99)                                */
/* --------------------------------------------------------------------------------------------- */

static inline void bine_upscale_sync_ops_init(BineUpscaleSyncOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_upscale_image_desc_init(BineUpscaleImageDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_dlss_feature_desc_init(BineDlssFeatureDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_dlss_eval_desc_init(BineDlssEvalDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->color);
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->motion);
    bine_upscale_image_desc_init(&desc->output);
}

static inline void bine_dlss_frame_gen_desc_init(BineDlssFrameGenDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_dlss_frame_gen_eval_desc_init(BineDlssFrameGenEvalDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->backbuffer);
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->motion);
    bine_upscale_image_desc_init(&desc->output);
    bine_upscale_image_desc_init(&desc->hudless);
}

static inline void bine_fsr411_config_init(BineFsr411Config *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_fsr411_frame_desc_init(BineFsr411FrameDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->color);
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->motion);
    bine_upscale_image_desc_init(&desc->output);
    desc->motion_scale[0] = 1.0f;
    desc->motion_scale[1] = 1.0f;
    desc->pre_exposure = 1.0f;
    desc->ring_slot = 0xFFFFFFFFu;
}

static inline void bine_fsr4_frame_desc_init(BineFsr4FrameDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->color);
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->motion);
    bine_upscale_image_desc_init(&desc->output);
}

static inline void bine_fg_amd_frame_desc_init(BineFgAmdFrameDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->color);
    bine_upscale_image_desc_init(&desc->hudless);
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->motion);
    bine_upscale_image_desc_init(&desc->output);
}

static inline void bine_vbao_ao_pass_desc_init(BineVbaoAoPassDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->ao_target);
    bine_upscale_image_desc_init(&desc->normals);
    desc->radius = 1.5f;
    desc->thickness = 0.4f;
    desc->power = 1.5f;
    desc->blur_taps = 2;
    desc->blur_depth = 0.05f;
    desc->blur_normal = 8.0f;
}

static inline void bine_vbao_debug_view_desc_init(BineVbaoDebugViewDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->ao_target);
    bine_upscale_image_desc_init(&desc->output);
}

static inline void bine_camera_pose_desc_init(BineCameraPoseDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_camera_motion_record_desc_init(BineCameraMotionRecordDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_camera_overlay_desc_init(BineCameraOverlayDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_upscale_stage_hints_init(BineUpscaleStageHints *hints) {
    if (hints == NULL) {
        return;
    }
    bine_base_zero(hints, sizeof(*hints));
    hints->struct_size = (uint32_t)sizeof(*hints);
    hints->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_upscale_draw_state_desc_init(BineUpscaleDrawStateDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_object_motion_config_init(BineObjectMotionConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    cfg->frame_slots = 4u;
    cfg->params_per_frame = 4096u;
    cfg->table_entries_per_frame = 65536u;
    cfg->enabled = 1;
}

static inline void bine_object_motion_draw_desc_init(BineObjectMotionDrawDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_object_motion_target_out_init(BineObjectMotionTargetOut *out) {
    if (out == NULL) {
        return;
    }
    bine_base_zero(out, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_scene_native_image_desc_init(BineSceneNativeImageDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    desc->depth = 1u;
    desc->mip_levels = 1u;
    desc->array_layers = 1u;
    desc->num_samples = 1u;
}

static inline void bine_scene_view_desc_init(BineSceneViewDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    desc->mip_count = 1u;
}

static inline void bine_scene_target_out_init(BineSceneTargetOut *out) {
    if (out == NULL) {
        return;
    }
    bine_base_zero(out, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_frame_gen_scene_desc_init(BineFrameGenSceneDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->color);
    bine_upscale_image_desc_init(&desc->depth);
    bine_upscale_image_desc_init(&desc->motion);
}

static inline void bine_frame_gen_output_desc_init(BineFrameGenOutputDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_upscaler_config_init(BineUpscalerConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    cfg->target_width = 1920u;
    cfg->target_height = 1080u;
    cfg->render_width = 1920u;
    cfg->render_height = 1080u;
}

static inline void bine_upscaler_runtime_params_init(BineUpscalerRuntimeParams *params) {
    if (params == NULL) {
        return;
    }
    bine_base_zero(params, sizeof(*params));
    params->struct_size = (uint32_t)sizeof(*params);
    params->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    params->output_width = 1920u;
    params->output_height = 1080u;
    params->reactive_scale = 1.0f;
    params->reactive_max = 0.9f;
    params->reactive_threshold = 0.2f;
    params->mip_bias_offset = -1.0f;
}

static inline void bine_upscaler_hdr_run_desc_init(BineUpscalerHdrRunDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->scene_color);
    bine_upscale_image_desc_init(&desc->input_color);
    bine_upscale_image_desc_init(&desc->input_depth);
}

static inline void bine_upscaler_scaled_run_desc_init(BineUpscalerScaledRunDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->input_color);
    bine_upscale_image_desc_init(&desc->input_depth);
    bine_upscale_image_desc_init(&desc->scene_depth_for_ui);
}

static inline void bine_upscaler_ui_only_desc_init(BineUpscalerUiOnlyDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    bine_upscale_image_desc_init(&desc->source_color);
    bine_upscale_image_desc_init(&desc->scene_depth_for_ui);
}

static inline void bine_dump_image_desc_init(BineDumpImageDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_image_diff_image_desc_init(BineImageDiffImageDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_image_diff_metrics_init(BineImageDiffMetrics *metrics) {
    if (metrics == NULL) {
        return;
    }
    bine_base_zero(metrics, sizeof(*metrics));
    metrics->struct_size = (uint32_t)sizeof(*metrics);
    metrics->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_cap_header_desc_init(BineCapHeaderDesc *hdr) {
    if (hdr == NULL) {
        return;
    }
    bine_base_zero(hdr, sizeof(*hdr));
    hdr->struct_size = (uint32_t)sizeof(*hdr);
    hdr->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_cap_record_desc_init(BineCapRecordDesc *rec) {
    if (rec == NULL) {
        return;
    }
    bine_base_zero(rec, sizeof(*rec));
    rec->struct_size = (uint32_t)sizeof(*rec);
    rec->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    rec->subgroup_size = 64u;
}

static inline void bine_trace_header_desc_init(BineTraceHeaderDesc *hdr) {
    if (hdr == NULL) {
        return;
    }
    bine_base_zero(hdr, sizeof(*hdr));
    hdr->struct_size = (uint32_t)sizeof(*hdr);
    hdr->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_trace_env_desc_init(BineTraceEnvDesc *env_desc) {
    if (env_desc == NULL) {
        return;
    }
    bine_base_zero(env_desc, sizeof(*env_desc));
    env_desc->struct_size = (uint32_t)sizeof(*env_desc);
    env_desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_trace_frame_desc_init(BineTraceFrameDesc *frame_desc) {
    if (frame_desc == NULL) {
        return;
    }
    bine_base_zero(frame_desc, sizeof(*frame_desc));
    frame_desc->struct_size = (uint32_t)sizeof(*frame_desc);
    frame_desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_trace_ref_image_desc_init(BineTraceRefImageDesc *img_desc) {
    if (img_desc == NULL) {
        return;
    }
    bine_base_zero(img_desc, sizeof(*img_desc));
    img_desc->struct_size = (uint32_t)sizeof(*img_desc);
    img_desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_trace_file_desc_init(BineTraceFileDesc *file_desc) {
    if (file_desc == NULL) {
        return;
    }
    bine_base_zero(file_desc, sizeof(*file_desc));
    file_desc->struct_size = (uint32_t)sizeof(*file_desc);
    file_desc->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_fsr4_status_out_init(BineFsr4StatusOut *out) {
    if (out == NULL) {
        return;
    }
    bine_base_zero(out, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_frame_gen_status_out_init(BineFrameGenStatusOut *out) {
    if (out == NULL) {
        return;
    }
    bine_base_zero(out, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_upscaler_status_out_init(BineUpscalerStatusOut *out) {
    if (out == NULL) {
        return;
    }
    bine_base_zero(out, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline void bine_gpu_upscale_api_init(BineGpuUpscaleApi *api) {
    if (api == NULL) {
        return;
    }
    bine_base_zero(api, sizeof(*api));
    api->struct_size = (uint32_t)sizeof(*api);
    api->abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
}

static inline int bine_gpu_upscale_api_usable(const BineGpuUpscaleApi *api) {
    return api != NULL && api->struct_size >= sizeof(BineGpuUpscaleApi) &&
           api->abi_version == BINE_GPU_UPSCALE_ABI_VERSION && api->upscaler_create != NULL &&
           api->frame_gen_create != NULL && api->scene_targets_create != NULL &&
           api->camera_motion_create != NULL && api->object_motion_create != NULL &&
           api->smaa_create != NULL && api->vbao_create != NULL &&
           api->image_diff_compare != NULL && api->binecap_serialize != NULL &&
           api->btrace_serialize != NULL;
}

BINE_EXTERN_C_END

#endif /* BINE_GPU_UPSCALE_ABI_H */

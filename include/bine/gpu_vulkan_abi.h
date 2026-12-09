/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 Vulkan Core Backend ABI (`include/bine/gpu_vulkan_abi.h`).
 *
 * Platform-neutral, pure C99 ABI between `BineCore` (`libbine_core.so` / `bine_core.dll`)
 * and frontends, layers, or tools (`bine-host`, `bine-replay`, and guest translation frontends)
 * covering:
 *   - Vulkan instance, surface, debug messenger, physical/logical device, queues, and VMA
 *   - Cached POD device capabilities & limits snapshot (`BineVkDeviceCaps`) for ~0 ns getters
 *   - NVIDIA limits / Wave32 emulation queries (`NvEmulation`)
 *   - SPIR-V shader module compilation (`CompileSPV`) and debug object naming
 *   - Cacheline-aligned timeline semaphore state (`BineVkTimelineSharedState`) for inline atomics
 *   - Primary and secondary transient command buffer pools (`CommandPool`, `SecondaryCommandPool`)
 *   - Batched update-after-bind descriptor set allocator (`DescriptorHeap`)
 *   - Segmented and dedicated staging buffer pool (`StagingBufferPool`) with pluggable or VMA backing
 *   - Window swapchain management, HDR10 PQ switching, and acquire/present synchronization
 *   - Disjoint buffer/address range hazard tracker (`AccessTracker`)
 *
 * Self-contained C99 header: compiles standalone without `<vulkan/vulkan.h>` and interoperates
 * seamlessly with `<vulkan/vulkan.h>` when included before or after this header (or when
 * `BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN` is defined). All structs are POD, start with `struct_size`
 * and `abi_version`, and use `BINE_PTR_FIELD` so 32-bit and 64-bit targets share identical
 * field offsets and sizes.
 */
#ifndef BINE_GPU_VULKAN_ABI_H
#define BINE_GPU_VULKAN_ABI_H

#include "base.h"

#if defined(BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN) && !defined(VK_VERSION_1_0) && !defined(VULKAN_H_)
#include <vulkan/vulkan.h>
#endif

/* Calling convention matching Vulkan's VKAPI_PTR on 32-bit Windows and default C ABI elsewhere. */
#if defined(_WIN32) && !defined(_WIN64)
#define BINE_GPU_VKAPI_PTR __stdcall
#else
#define BINE_GPU_VKAPI_PTR
#endif

/* Dispatchable Vulkan and VMA handles: pointer types on both 32-bit and 64-bit targets,
 * type-identical to `<vulkan/vulkan_core.h>`'s `VK_DEFINE_HANDLE` declarations regardless
 * of include order. Wrap in `BINE_PTR_FIELD` inside ABI structs. */
typedef struct VkInstance_T *BineGpuVkInstance;
typedef struct VkPhysicalDevice_T *BineGpuVkPhysicalDevice;
typedef struct VkDevice_T *BineGpuVkDevice;
typedef struct VkQueue_T *BineGpuVkQueue;
typedef struct VkCommandBuffer_T *BineGpuVkCommandBuffer;
typedef struct VmaAllocator_T *BineGpuVmaAllocator;

/* Non-dispatchable Vulkan handles: 8 bytes on both 64-bit (`struct Vk*_T *`) and 32-bit
 * (`uint64_t`), matching `VK_DEFINE_NON_DISPATCHABLE_HANDLE` in `<vulkan/vulkan_core.h>`. */
#if BINE_IS_64BIT
typedef struct VkSurfaceKHR_T *BineGpuVkSurfaceKHR;
typedef struct VkSwapchainKHR_T *BineGpuVkSwapchainKHR;
typedef struct VkSemaphore_T *BineGpuVkSemaphore;
typedef struct VkCommandPool_T *BineGpuVkCommandPool;
typedef struct VkDescriptorPool_T *BineGpuVkDescriptorPool;
typedef struct VkDescriptorSetLayout_T *BineGpuVkDescriptorSetLayout;
typedef struct VkDescriptorSet_T *BineGpuVkDescriptorSet;
typedef struct VkShaderModule_T *BineGpuVkShaderModule;
typedef struct VkImage_T *BineGpuVkImage;
typedef struct VkImageView_T *BineGpuVkImageView;
typedef struct VkBuffer_T *BineGpuVkBuffer;
typedef struct VkDeviceMemory_T *BineGpuVkDeviceMemory;
#else
typedef uint64_t BineGpuVkSurfaceKHR;
typedef uint64_t BineGpuVkSwapchainKHR;
typedef uint64_t BineGpuVkSemaphore;
typedef uint64_t BineGpuVkCommandPool;
typedef uint64_t BineGpuVkDescriptorPool;
typedef uint64_t BineGpuVkDescriptorSetLayout;
typedef uint64_t BineGpuVkDescriptorSet;
typedef uint64_t BineGpuVkShaderModule;
typedef uint64_t BineGpuVkImage;
typedef uint64_t BineGpuVkImageView;
typedef uint64_t BineGpuVkBuffer;
typedef uint64_t BineGpuVkDeviceMemory;
#endif

typedef void(BINE_GPU_VKAPI_PTR *BineGpuPFN_vkVoidFunction)(void);
typedef BineGpuPFN_vkVoidFunction(BINE_GPU_VKAPI_PTR *BineGpuPFN_vkGetInstanceProcAddr)(
    BineGpuVkInstance instance, const char *pName);
typedef BineGpuPFN_vkVoidFunction(BINE_GPU_VKAPI_PTR *BineGpuPFN_vkGetDeviceProcAddr)(
    BineGpuVkDevice device, const char *pName);

BINE_EXTERN_C_BEGIN

#define BINE_GPU_VULKAN_ABI_VERSION 1u
#define BINE_GPU_VULKAN_ENTRY_SYMBOL "bine_gpu_vulkan_get_api"
#define BINE_VK_NO_QUEUE_FAMILY 0xFFFFFFFFu
#define BINE_VK_TARGET_API_VERSION_1_3 ((1u << 22) | (3u << 12))

/* Opaque backend object handles owned by `BineCore`. */
typedef struct BineVkInstanceOpaque *BineVkInstanceHandle;
typedef struct BineVkTimelineOpaque *BineVkTimelineHandle;
typedef struct BineVkCommandPoolOpaque *BineVkCommandPoolHandle;
typedef struct BineVkSecondaryCommandPoolOpaque *BineVkSecondaryCommandPoolHandle;
typedef struct BineVkDescriptorHeapOpaque *BineVkDescriptorHeapHandle;
typedef struct BineVkStagingPoolOpaque *BineVkStagingPoolHandle;
typedef struct BineVkSwapchainOpaque *BineVkSwapchainHandle;
typedef struct BineVkAccessTrackerOpaque *BineVkAccessTrackerHandle;

/* Tri-state configuration switch (`AUTO` defers to environment / core default). */
typedef enum BineVkTriState {
    BINE_VK_TRISTATE_AUTO = -1,
    BINE_VK_TRISTATE_OFF  = 0,
    BINE_VK_TRISTATE_ON   = 1
} BineVkTriState;

/* Host windowing system kind (values match `Frontend::WindowSystemType`). */
typedef enum BineVkWindowSystemType {
    BINE_VK_WINDOW_HEADLESS = 0,
    BINE_VK_WINDOW_WINDOWS  = 1,
    BINE_VK_WINDOW_X11      = 2,
    BINE_VK_WINDOW_WAYLAND  = 3,
    BINE_VK_WINDOW_METAL    = 4
} BineVkWindowSystemType;

/* Swapchain present modes (values match `VkPresentModeKHR`, plus `AUTO`). */
typedef enum BineVkPresentMode {
    BINE_VK_PRESENT_MODE_IMMEDIATE    = 0u,
    BINE_VK_PRESENT_MODE_MAILBOX      = 1u,
    BINE_VK_PRESENT_MODE_FIFO         = 2u,
    BINE_VK_PRESENT_MODE_FIFO_RELAXED = 3u,
    BINE_VK_PRESENT_MODE_AUTO         = 0x7FFFFFFF
} BineVkPresentMode;

/* NVIDIA limits / Wave32 emulation profile (`BB_EMULATE_NV_LIMITS`). */
typedef enum BineVkNvLimitsMode {
    BINE_VK_NV_LIMITS_OFF    = 0u,
    BINE_VK_NV_LIMITS_PASCAL = 1u,
    BINE_VK_NV_LIMITS_TURING = 2u,
    BINE_VK_NV_LIMITS_AUTO   = 0x7FFFFFFF
} BineVkNvLimitsMode;

/* Logical buffer memory placement for staging and device buffer allocations. */
typedef enum BineVkMemoryKind {
    BINE_VK_MEMORY_DEVICE_LOCAL  = 0u,
    BINE_VK_MEMORY_HOST_UNCACHED = 1u,
    BINE_VK_MEMORY_HOST_CACHED   = 2u,
    BINE_VK_MEMORY_STREAM        = 3u,
    BINE_VK_MEMORY_SPARSE        = 4u
} BineVkMemoryKind;

/* Access hazard kind for `AccessTracker`. */
typedef enum BineVkAccessKind {
    BINE_VK_ACCESS_READ  = 0u,
    BINE_VK_ACCESS_WRITE = 1u
} BineVkAccessKind;

/* WSI latency sample kind passed to `BineVkWsiLatencyFn`. */
typedef enum BineVkWsiLatencyMetric {
    BINE_VK_WSI_LATENCY_ACQUIRE = 0u,
    BINE_VK_WSI_LATENCY_PRESENT = 1u
} BineVkWsiLatencyMetric;

/* `BineVkDeviceCaps::core_feature_flags` bitmask (64-bit). */
#define BINE_VK_FEAT_STORAGE_IMAGE_WRITE_WITHOUT_FMT (1ull << 0)
#define BINE_VK_FEAT_SAMPLER_ANISOTROPY              (1ull << 1)
#define BINE_VK_FEAT_DEPTH_BOUNDS                    (1ull << 2)
#define BINE_VK_FEAT_SHADER_INT16                    (1ull << 3)
#define BINE_VK_FEAT_SHADER_INT64                    (1ull << 4)
#define BINE_VK_FEAT_SHADER_FLOAT64                  (1ull << 5)
#define BINE_VK_FEAT_BINDLESS                        (1ull << 6)
#define BINE_VK_FEAT_BUFFER_DEVICE_ADDRESS           (1ull << 7)
#define BINE_VK_FEAT_BUFFER_ADDRESS_REPLAY           (1ull << 8)
#define BINE_VK_FEAT_SHADER_DRAW_PARAMETERS          (1ull << 9)
#define BINE_VK_FEAT_OCCLUSION_QUERY_PRECISE         (1ull << 10)
#define BINE_VK_FEAT_INHERITED_QUERIES               (1ull << 11)
#define BINE_VK_FEAT_GEOMETRY_SHADER                 (1ull << 12)
#define BINE_VK_FEAT_TESSELLATION_SHADER             (1ull << 13)
#define BINE_VK_FEAT_LOGIC_OP                        (1ull << 14)
#define BINE_VK_FEAT_SHADER_FLOAT16                  (1ull << 15)
#define BINE_VK_FEAT_SHADER_INT8                     (1ull << 16)
#define BINE_VK_FEAT_BUFFER_INT64_ATOMICS            (1ull << 17)
#define BINE_VK_FEAT_SHARED_INT64_ATOMICS            (1ull << 18)
#define BINE_VK_FEAT_SUBGROUP_SIZE_CONTROL           (1ull << 19)
#define BINE_VK_FEAT_COMPUTE_FULL_SUBGROUPS          (1ull << 20)
#define BINE_VK_FEAT_STORAGE_BUFFER_8BIT             (1ull << 21)
#define BINE_VK_FEAT_SHADER_INTEGER_DOT_PRODUCT      (1ull << 22)
#define BINE_VK_FEAT_STORAGE_IMAGE_EXTENDED_FORMATS  (1ull << 23)
#define BINE_VK_FEAT_VULKAN_MEMORY_MODEL             (1ull << 24)
#define BINE_VK_FEAT_ROBUST_BUFFER_ACCESS2           (1ull << 25)
#define BINE_VK_FEAT_BLOCK_TEXEL_VIEW                (1ull << 26)
#define BINE_VK_FEAT_GPL_FAST_LINKING                (1ull << 27)
#define BINE_VK_FEAT_GPL_INDEPENDENT_INTERPOLATION   (1ull << 28)
#define BINE_VK_FEAT_BUFFER_MARKER_2                 (1ull << 29)
#define BINE_VK_FEAT_LIST_RESTART                    (1ull << 30)
#define BINE_VK_FEAT_PATCH_LIST_RESTART              (1ull << 31)
#define BINE_VK_FEAT_VIEW_2D_OF_3D                   (1ull << 32)
#define BINE_VK_FEAT_SUBGROUP_CLOCK                  (1ull << 33)
#define BINE_VK_FEAT_DERIVATIVES_LINEAR              (1ull << 34)
#define BINE_VK_FEAT_WORKGROUP_LAYOUT_16BIT          (1ull << 35)
#define BINE_VK_FEAT_ATOMIC_FLOAT_BUFFER_MINMAX      (1ull << 36)
#define BINE_VK_FEAT_ATOMIC_FLOAT_IMAGE_MINMAX       (1ull << 37)
#define BINE_VK_FEAT_DYNAMIC_COLOR_WRITE_MASK        (1ull << 38)
#define BINE_VK_FEAT_DYNAMIC_DEPTH_CLIP_ENABLE       (1ull << 39)
#define BINE_VK_FEAT_DYNAMIC_DEPTH_CLAMP_ENABLE      (1ull << 40)
#define BINE_VK_FEAT_DYNAMIC_DEPTH_CLIP_NEG_ONE_ONE  (1ull << 41)
#define BINE_VK_FEAT_VALIDATION_ENABLED              (1ull << 42)
#define BINE_VK_FEAT_EMULATES_NV_LIMITS              (1ull << 43)
#define BINE_VK_FEAT_IS_INTEGRATED                   (1ull << 44)
#define BINE_VK_FEAT_IS_AMD_GFX8                     (1ull << 45)

/* `BineVkDeviceCaps::ext_flags` bitmask (64-bit). */
#define BINE_VK_EXT_MAINTENANCE_5                    (1ull << 0)
#define BINE_VK_EXT_MAINTENANCE_7                    (1ull << 1)
#define BINE_VK_EXT_MAINTENANCE_8                    (1ull << 2)
#define BINE_VK_EXT_BUFFER_MARKER                    (1ull << 3)
#define BINE_VK_EXT_FEEDBACK_LOOP                    (1ull << 4)
#define BINE_VK_EXT_DEPTH_RANGE_UNRESTRICTED         (1ull << 5)
#define BINE_VK_EXT_DYNAMIC_STATE_3                  (1ull << 6)
#define BINE_VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACH  (1ull << 7)
#define BINE_VK_EXT_CUSTOM_BORDER_COLOR              (1ull << 8)
#define BINE_VK_EXT_DEPTH_CLIP_CONTROL               (1ull << 9)
#define BINE_VK_EXT_DEPTH_CLIP_ENABLE                (1ull << 10)
#define BINE_VK_EXT_VERTEX_INPUT_DYNAMIC_STATE       (1ull << 11)
#define BINE_VK_EXT_GRAPHICS_PIPELINE_LIBRARY        (1ull << 12)
#define BINE_VK_EXT_MULTI_DRAW                       (1ull << 13)
#define BINE_VK_EXT_LIST_RESTART                     (1ull << 14)
#define BINE_VK_EXT_EXPLICIT_VERTEX_PARAMETER        (1ull << 15)
#define BINE_VK_EXT_BARYCENTRIC                      (1ull << 16)
#define BINE_VK_EXT_PROVOKING_VERTEX                 (1ull << 17)
#define BINE_VK_EXT_STENCIL_EXPORT                   (1ull << 18)
#define BINE_VK_EXT_IMAGE_LOAD_STORE_LOD             (1ull << 19)
#define BINE_VK_EXT_AMD_GCN_SHADER                   (1ull << 20)
#define BINE_VK_EXT_TRINARY_MINMAX                   (1ull << 21)
#define BINE_VK_EXT_NV_MIXED_SAMPLES                 (1ull << 22)
#define BINE_VK_EXT_AMD_MIXED_SAMPLES                (1ull << 23)
#define BINE_VK_EXT_ATOMIC_FLOAT                     (1ull << 24)
#define BINE_VK_EXT_ATOMIC_FLOAT2                    (1ull << 25)
#define BINE_VK_EXT_WORKGROUP_LAYOUT                 (1ull << 26)
#define BINE_VK_EXT_VIEW_2D_OF_3D                    (1ull << 27)
#define BINE_VK_EXT_IMAGE_VIEW_MIN_LOD               (1ull << 28)
#define BINE_VK_EXT_MEMORY_BUDGET                    (1ull << 29)
#define BINE_VK_EXT_DEVICE_FAULT                     (1ull << 30)
#define BINE_VK_EXT_MEMORY_FD                        (1ull << 31)
#define BINE_VK_EXT_DMA_BUF                          (1ull << 32)
#define BINE_VK_EXT_MEMORY_HOST                      (1ull << 33)
#define BINE_VK_EXT_GUEST_UNCACHED                   (1ull << 34)
#define BINE_VK_EXT_COMPUTE_DERIVATIVES              (1ull << 35)
#define BINE_VK_EXT_MIXED_FLOAT_DOT                  (1ull << 36)
#define BINE_VK_EXT_COOPERATIVE_MATRIX               (1ull << 37)
#define BINE_VK_EXT_FLOAT8                           (1ull << 38)
#define BINE_VK_EXT_SHADER_CLOCK                     (1ull << 39)
#define BINE_VK_EXT_PRESENT_ID                       (1ull << 40)
#define BINE_VK_EXT_LOW_LATENCY2                     (1ull << 41)
#define BINE_VK_EXT_ANTI_LAG                         (1ull << 42)
#define BINE_VK_EXT_DESCRIPTOR_HEAP                  (1ull << 43)

/* Native window handles for platform surface creation (X11, Wayland, Win32, or Headless). */
typedef struct BineVkWindowSurfaceDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t window_system_type; /* BineVkWindowSystemType */
    uint32_t reserved;
    BINE_PTR_FIELD(void *, display_connection); /* X11 Display*, wl_display*, or Win32 HINSTANCE */
    BINE_PTR_FIELD(void *, render_surface);     /* X11 Window (cast to void*), wl_surface*, HWND */
} BineVkWindowSurfaceDesc;

BINE_STATIC_ASSERT(sizeof(BineVkWindowSurfaceDesc) == 32u,
                   "BineVkWindowSurfaceDesc must be 32 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkWindowSurfaceDesc, display_connection) == 16u,
                   "BineVkWindowSurfaceDesc::display_connection must be at offset 16");
BINE_STATIC_ASSERT(offsetof(BineVkWindowSurfaceDesc, render_surface) == 24u,
                   "BineVkWindowSurfaceDesc::render_surface must be at offset 24");

/* Startup format capability expectation passed by a frontend so `BineCore` pre-caches format
 * features and logs missing capabilities without any frontend/console format tables in `bine`. */
typedef struct BineVkFormatRequirement {
    uint32_t vk_format;          /* VkFormat */
    uint32_t category;           /* 0 = surface/color, 1 = depth/stencil */
    uint32_t format_tag_a;       /* frontend diagnostic tag A */
    uint32_t format_tag_b;       /* frontend diagnostic tag B */
    uint64_t required_features2; /* VkFormatFeatureFlags2 */
} BineVkFormatRequirement;

BINE_STATIC_ASSERT(sizeof(BineVkFormatRequirement) == 24u,
                   "BineVkFormatRequirement must be 24 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkFormatRequirement, required_features2) == 16u,
                   "BineVkFormatRequirement::required_features2 must be at offset 16");

/* Layout-compatible with `VkDescriptorPoolSize`. */
typedef struct BineVkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptor_count;
} BineVkDescriptorPoolSize;

BINE_STATIC_ASSERT(sizeof(BineVkDescriptorPoolSize) == 8u,
                   "BineVkDescriptorPoolSize must be 8 bytes");

/* Arguments and cached result for `vkGetPhysicalDeviceImageFormatProperties2`. */
typedef struct BineVkImageFormatQuery {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t format;       /* VkFormat */
    uint32_t image_type;   /* VkImageType */
    uint32_t tiling;       /* VkImageTiling */
    uint32_t usage;        /* VkImageUsageFlags */
    uint32_t create_flags; /* VkImageCreateFlags */
    uint32_t reserved;
} BineVkImageFormatQuery;

BINE_STATIC_ASSERT(sizeof(BineVkImageFormatQuery) == 32u,
                   "BineVkImageFormatQuery must be 32 bytes");

typedef struct BineVkImageFormatResult {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t vk_result; /* VkResult */
    uint32_t max_extent_width;
    uint32_t max_extent_height;
    uint32_t max_extent_depth;
    uint32_t max_mip_levels;
    uint32_t max_array_layers;
    uint32_t sample_counts;
    uint32_t reserved;
    uint64_t max_resource_size;
} BineVkImageFormatResult;

BINE_STATIC_ASSERT(sizeof(BineVkImageFormatResult) == 48u,
                   "BineVkImageFormatResult must be 48 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkImageFormatResult, max_resource_size) == 40u,
                   "BineVkImageFormatResult::max_resource_size must be at offset 40");

/* Host callbacks decoupling frontend/OS specifics from `bine/gpu/vulkan/`. */
typedef void (*BineVkPreInstanceCreateFn)(void *user_data);
typedef uint32_t (*BineVkQueryInstanceExtsFn)(void *user_data, const char **out_names,
                                              uint32_t max_names);
typedef uint32_t (*BineVkQueryDeviceExtsFn)(void *user_data, BineGpuVkInstance instance,
                                            BineGpuVkPhysicalDevice physical_device,
                                            const char **out_names, uint32_t max_names);
typedef void (*BineVkExtraDeviceExtsFailedFn)(void *user_data, int32_t vk_result);
typedef void (*BineVkDeviceCreatedFn)(void *user_data, BineGpuVkInstance instance,
                                      BineGpuVkPhysicalDevice physical_device,
                                      BineGpuVkDevice device);
typedef void (*BineVkNoteIntegratedFn)(void *user_data, int32_t is_integrated);
typedef void (*BineVkShaderStatsAvailableFn)(void *user_data, int32_t available);
typedef void (*BineVkDeviceMemoryEventFn)(void *user_data, uint32_t memory_type,
                                          BineGpuVkDeviceMemory memory, uint64_t size,
                                          int32_t is_alloc, uint64_t vma_block_size);
typedef void (*BineVkDeviceLostFn)(void *user_data, const char *context);
typedef int32_t (*BineVkCreateSurfaceFn)(BineGpuVkInstance instance, void *user_data,
                                         BineGpuVkSurfaceKHR *out_surface);
typedef void (*BineVkNoteTimelineSemaphoreFn)(void *user_data, BineGpuVkSemaphore semaphore);
typedef void (*BineVkQueueLockFn)(void *user_data, const char *reason);
typedef void (*BineVkQueueUnlockFn)(void *user_data);
typedef void (*BineVkSwapchainLifecycleFn)(void *user_data, BineGpuVkSwapchainKHR swapchain);
typedef void (*BineVkWsiLatencyFn)(void *user_data, uint32_t metric, uint64_t duration_ns);
typedef void (*BineVkPresentTimelineFn)(void *user_data, uint64_t duration_ns);

/* Instance & device creation descriptor (`bine_vk_instance_config_init`). */
typedef struct BineVkInstanceConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t device_index;             /* < 0 picks highest-ranked physical device */
    uint32_t target_api_version;      /* 0 defaults to Vulkan 1.3 */
    uint32_t window_system_type;      /* BineVkWindowSystemType */
    uint32_t enable_validation;       /* 0 or 1 */
    uint32_t validation_core;         /* 0 or 1 */
    uint32_t validation_sync;         /* 0 or 1 */
    uint32_t hdr_allowed;             /* 0 or 1 */
    uint32_t nv_limits_mode;          /* BineVkNvLimitsMode */
    int32_t imitate_nvidia;           /* BineVkTriState */
    int32_t unified_memory_override;  /* BineVkTriState */
    int32_t anti_lag;                 /* BineVkTriState */
    int32_t readback_queue;           /* BineVkTriState */
    int32_t async_compute_queue;      /* BineVkTriState */
    int32_t robustness;               /* BineVkTriState */
    int32_t bindless_wanted;          /* BineVkTriState */
    int32_t gpl_wanted;               /* BineVkTriState */
    int32_t multi_draw_wanted;        /* BineVkTriState */
    int32_t shader_stats_wanted;      /* BineVkTriState */
    int32_t guest_uncached;           /* BineVkTriState */
    int32_t big_alloc_stacks;         /* BineVkTriState */
    int32_t descriptor_heap_wanted;   /* BineVkTriState */
    uint32_t format_requirement_count;
    uint32_t bindless_image_capacity_total;
    uint32_t bindless_sampler_capacity;
    uint32_t bindless_min_push_constants_size;
    uint32_t reserved0;
    uint64_t vram_limit_bytes; /* 0 = env / unlimited */
    uint64_t vma_block_bytes;  /* 0 = 64 MiB / env */
    BINE_PTR_FIELD(const char *, app_name);
    BINE_PTR_FIELD(const char *, engine_name);
    BINE_PTR_FIELD(const char *, bundled_vk_layer_path);
    BINE_PTR_FIELD(const char *, wave_override_spec);
    BINE_PTR_FIELD(const char *, compute_wave64_hashes);
    BINE_PTR_FIELD(const BineVkFormatRequirement *, format_requirements);
    BINE_PTR_FIELD(const BineEnvOps *, env_ops);
    BINE_PTR_FIELD(const BineLogSink *, log_sink);
    BINE_PTR_FIELD(BineVkPreInstanceCreateFn, on_pre_instance_create);
    BINE_PTR_FIELD(BineVkQueryInstanceExtsFn, query_extra_instance_extensions);
    BINE_PTR_FIELD(BineVkQueryDeviceExtsFn, query_extra_device_extensions);
    BINE_PTR_FIELD(BineVkExtraDeviceExtsFailedFn, on_extra_device_extensions_failed);
    BINE_PTR_FIELD(BineVkDeviceCreatedFn, on_device_created);
    BINE_PTR_FIELD(BineVkNoteIntegratedFn, on_device_integrated);
    BINE_PTR_FIELD(BineVkShaderStatsAvailableFn, on_shader_stats_available);
    BINE_PTR_FIELD(BineVkDeviceMemoryEventFn, on_device_memory_event);
    BINE_PTR_FIELD(BineVkDeviceLostFn, on_device_lost);
    BINE_PTR_FIELD(void *, user_data);
} BineVkInstanceConfig;

BINE_STATIC_ASSERT(sizeof(BineVkInstanceConfig) == 272u,
                   "BineVkInstanceConfig must be 272 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkInstanceConfig, vram_limit_bytes) == 112u,
                   "BineVkInstanceConfig::vram_limit_bytes must be at offset 112");
BINE_STATIC_ASSERT(offsetof(BineVkInstanceConfig, app_name) == 128u,
                   "BineVkInstanceConfig::app_name must be at offset 128");
BINE_STATIC_ASSERT(offsetof(BineVkInstanceConfig, user_data) == 264u,
                   "BineVkInstanceConfig::user_data must be at offset 264");

/* Descriptor for wrapping externally owned or mock Vulkan handles into `BineVkInstanceHandle`. */
typedef struct BineVkExternalDeviceDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkInstance, instance);
    BINE_PTR_FIELD(BineGpuVkPhysicalDevice, physical_device);
    BINE_PTR_FIELD(BineGpuVkDevice, device);
    BINE_PTR_FIELD(BineGpuVkQueue, graphics_queue);
    BINE_PTR_FIELD(BineGpuVmaAllocator, allocator);
    BINE_PTR_FIELD(BineGpuPFN_vkGetInstanceProcAddr, get_instance_proc_addr);
    BINE_PTR_FIELD(BineGpuPFN_vkGetDeviceProcAddr, get_device_proc_addr);
    uint32_t graphics_queue_family;
    uint32_t subgroup_size;
    uint64_t non_coherent_atom_size;
} BineVkExternalDeviceDesc;

BINE_STATIC_ASSERT(sizeof(BineVkExternalDeviceDesc) == 80u,
                   "BineVkExternalDeviceDesc must be 80 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkExternalDeviceDesc, graphics_queue_family) == 64u,
                   "BineVkExternalDeviceDesc::graphics_queue_family must be at offset 64");

/* Cached POD snapshot of handles, queues, limits, and enabled features/extensions.
 * Frontends cache this struct by value so hot-path getters compile to direct register loads. */
typedef struct BineVkDeviceCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkInstance, instance);
    BINE_PTR_FIELD(BineGpuVkPhysicalDevice, physical_device);
    BINE_PTR_FIELD(BineGpuVkDevice, device);
    BINE_PTR_FIELD(BineGpuVmaAllocator, allocator);
    BINE_PTR_FIELD(BineGpuVkQueue, graphics_queue);
    BINE_PTR_FIELD(BineGpuVkQueue, present_queue);
    BINE_PTR_FIELD(BineGpuVkQueue, readback_queue);
    BINE_PTR_FIELD(BineGpuVkQueue, async_compute_queue);
    BINE_PTR_FIELD(BineGpuPFN_vkGetInstanceProcAddr, get_instance_proc_addr);
    BINE_PTR_FIELD(BineGpuPFN_vkGetDeviceProcAddr, get_device_proc_addr);
    uint32_t graphics_family;
    uint32_t present_family;
    uint32_t readback_family;
    uint32_t compute_family;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t api_version;
    uint32_t driver_version;
    uint32_t device_type; /* VkPhysicalDeviceType */
    uint32_t driver_id;   /* VkDriverId */
    uint32_t native_subgroup_size;
    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t required_subgroup_size_stages;
    uint32_t max_compute_shared_memory_size;
    float max_sampler_anisotropy;
    float max_sampler_lod_bias;
    uint64_t non_coherent_atom_size;
    uint64_t min_storage_buffer_offset_alignment;
    uint64_t min_uniform_buffer_offset_alignment;
    uint64_t total_memory_budget;
    uint32_t max_push_descriptors;
    uint32_t max_push_constants_size;
    uint32_t max_multi_draw_count;
    uint32_t max_sampler_allocation_count;
    uint32_t max_framebuffer_width;
    uint32_t max_framebuffer_height;
    uint32_t max_viewport_width;
    uint32_t max_viewport_height;
    uint32_t max_vertex_input_binding_stride;
    uint32_t depth_sample_counts;
    uint32_t color_sample_counts;
    uint32_t reserved0;
    uint64_t core_feature_flags; /* BINE_VK_FEAT_* */
    uint64_t ext_flags;          /* BINE_VK_EXT_* */
    char device_name[256];
} BineVkDeviceCaps;

BINE_STATIC_ASSERT(sizeof(BineVkDeviceCaps) == 512u, "BineVkDeviceCaps must be 512 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkDeviceCaps, graphics_family) == 88u,
                   "BineVkDeviceCaps::graphics_family must be at offset 88");
BINE_STATIC_ASSERT(offsetof(BineVkDeviceCaps, non_coherent_atom_size) == 160u,
                   "BineVkDeviceCaps::non_coherent_atom_size must be at offset 160");
BINE_STATIC_ASSERT(offsetof(BineVkDeviceCaps, core_feature_flags) == 240u,
                   "BineVkDeviceCaps::core_feature_flags must be at offset 240");
BINE_STATIC_ASSERT(offsetof(BineVkDeviceCaps, device_name) == 256u,
                   "BineVkDeviceCaps::device_name must be at offset 256");

/* Timeline semaphore creation config and 64-byte shared atomic state. */
typedef struct BineVkTimelineConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    int64_t poll_interval_us;  /* < 0 uses env / 50 us default; 0 disables TSC throttle */
    uint64_t tsc_frequency_hz; /* 0 uses 1 GHz default */
    int32_t watchdog_enabled;  /* BineVkTriState */
    uint32_t reserved;
    BINE_PTR_FIELD(BineVkNoteTimelineSemaphoreFn, on_note_timeline);
    BINE_PTR_FIELD(BineVkDeviceLostFn, on_device_lost);
    BINE_PTR_FIELD(void *, user_data);
} BineVkTimelineConfig;

BINE_STATIC_ASSERT(sizeof(BineVkTimelineConfig) == 56u,
                   "BineVkTimelineConfig must be 56 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkTimelineConfig, on_note_timeline) == 32u,
                   "BineVkTimelineConfig::on_note_timeline must be at offset 32");

/* Cacheline-aligned shared atomic state owned by `BineVkTimelineHandle`.
 * Frontends may perform atomic acquire loads on `gpu_tick` / `current_tick` and atomic
 * fetch_add(1, release) on `current_tick` inline with zero cross-DSO call overhead. */
typedef struct BINE_ALIGNAS(64) BineVkTimelineSharedState {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkSemaphore semaphore;
    uint64_t current_tick;
    uint64_t gpu_tick;
    int64_t last_read_tsc;
    int64_t poll_tsc_interval;
    uint64_t reserved[2];
} BineVkTimelineSharedState;

BINE_STATIC_ASSERT(sizeof(BineVkTimelineSharedState) == 64u,
                   "BineVkTimelineSharedState must be 64 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkTimelineSharedState, semaphore) == 8u,
                   "BineVkTimelineSharedState::semaphore must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineVkTimelineSharedState, current_tick) == 16u,
                   "BineVkTimelineSharedState::current_tick must be at offset 16");
BINE_STATIC_ASSERT(offsetof(BineVkTimelineSharedState, gpu_tick) == 24u,
                   "BineVkTimelineSharedState::gpu_tick must be at offset 24");

/* Pluggable staging buffer backing callbacks (optional custom frontend buffer allocator; when NULL,
 * `BineCore` allocates VMA-backed `VkBuffer`s directly, ready for Task 2). */
typedef int32_t (*BineVkStagingBufferAllocFn)(void *user_data, uint64_t byte_size,
                                              uint32_t memory_type, const char *debug_name,
                                              void **out_user_buffer, BineGpuVkBuffer *out_vk_buffer,
                                              uint8_t **out_mapped, uint64_t *out_capacity_bytes);
typedef void (*BineVkStagingBufferFreeFn)(void *user_data, void *user_buffer);
typedef void (*BineVkStagingBufferRangeFn)(void *user_data, void *user_buffer, uint64_t offset,
                                           uint64_t size);

typedef struct BineVkStagingBufferOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineVkStagingBufferAllocFn, alloc);
    BINE_PTR_FIELD(BineVkStagingBufferFreeFn, free_buf);
    BINE_PTR_FIELD(BineVkStagingBufferRangeFn, flush);
    BINE_PTR_FIELD(BineVkStagingBufferRangeFn, invalidate);
    BINE_PTR_FIELD(void *, user_data);
} BineVkStagingBufferOps;

BINE_STATIC_ASSERT(sizeof(BineVkStagingBufferOps) == 48u,
                   "BineVkStagingBufferOps must be 48 bytes");

typedef uint64_t (*BineVkStagingCurrentTickFn)(void *user_data);
typedef int32_t (*BineVkStagingIsFreeFn)(void *user_data, uint64_t tick);

typedef struct BineVkStagingTickOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineVkStagingCurrentTickFn, current_tick);
    BINE_PTR_FIELD(BineVkStagingIsFreeFn, is_free);
    BINE_PTR_FIELD(void *, user_data);
} BineVkStagingTickOps;

BINE_STATIC_ASSERT(sizeof(BineVkStagingTickOps) == 32u,
                   "BineVkStagingTickOps must be 32 bytes");

typedef struct BineVkStagingPoolConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t keep_upload_bytes;       /* 0 = default 512 MiB / env */
    int64_t vram_idle_ttl_ms;         /* < 0 = default 3000 ms / env; 0 = disabled */
    uint32_t initial_upload_segments; /* 0 = default 8; UINT32_MAX = 0 initial segments */
    uint32_t reserved;
    BINE_PTR_FIELD(BineVkTimelineHandle, timeline);          /* used if tick_ops == NULL */
    BINE_PTR_FIELD(const BineVkStagingTickOps *, tick_ops);  /* optional custom tick source */
    BINE_PTR_FIELD(const BineVkStagingBufferOps *, buffer_ops); /* NULL = internal VMA buffers */
} BineVkStagingPoolConfig;

BINE_STATIC_ASSERT(sizeof(BineVkStagingPoolConfig) == 56u,
                   "BineVkStagingPoolConfig must be 56 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkStagingPoolConfig, timeline) == 32u,
                   "BineVkStagingPoolConfig::timeline must be at offset 32");

typedef struct BineVkStagingSlice {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(uint8_t *, mapped);
    BINE_PTR_FIELD(void *, user_buffer);
    BineGpuVkBuffer vk_buffer;
    uint64_t offset;
    uint64_t size;
    uint32_t memory_type; /* BineVkMemoryKind */
    uint32_t reserved;
} BineVkStagingSlice;

BINE_STATIC_ASSERT(sizeof(BineVkStagingSlice) == 56u, "BineVkStagingSlice must be 56 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkStagingSlice, vk_buffer) == 24u,
                   "BineVkStagingSlice::vk_buffer must be at offset 24");
BINE_STATIC_ASSERT(offsetof(BineVkStagingSlice, offset) == 32u,
                   "BineVkStagingSlice::offset must be at offset 32");

/* Swapchain creation config & live POD state snapshot for 0-ns inline getters. */
typedef struct BineVkSwapchainConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    BineVkWindowSurfaceDesc surface_desc;
    uint32_t initial_width;
    uint32_t initial_height;
    uint32_t requested_present_mode; /* BineVkPresentMode */
    uint32_t requested_image_count;  /* 0 = minImageCount + 1 (or env) */
    uint32_t hdr_allowed;            /* 0 or 1 */
    int32_t nvidia_mailbox_override; /* BineVkTriState */
    BINE_PTR_FIELD(const char *, present_mode_name); /* optional name ("Mailbox", "Fifo", ...) */
    BINE_PTR_FIELD(BineVkCreateSurfaceFn, create_surface);
    BINE_PTR_FIELD(BineVkQueueLockFn, lock_queue);
    BINE_PTR_FIELD(BineVkQueueUnlockFn, unlock_queue);
    BINE_PTR_FIELD(BineVkSwapchainLifecycleFn, on_swapchain_created);
    BINE_PTR_FIELD(BineVkSwapchainLifecycleFn, on_swapchain_destroying);
    BINE_PTR_FIELD(BineVkWsiLatencyFn, on_wsi_latency_ns);
    BINE_PTR_FIELD(BineVkPresentTimelineFn, on_present_timeline);
    BINE_PTR_FIELD(void *, user_data);
} BineVkSwapchainConfig;

BINE_STATIC_ASSERT(sizeof(BineVkSwapchainConfig) == 136u,
                   "BineVkSwapchainConfig must be 136 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkSwapchainConfig, initial_width) == 40u,
                   "BineVkSwapchainConfig::initial_width must be at offset 40");
BINE_STATIC_ASSERT(offsetof(BineVkSwapchainConfig, present_mode_name) == 64u,
                   "BineVkSwapchainConfig::present_mode_name must be at offset 64");
BINE_STATIC_ASSERT(offsetof(BineVkSwapchainConfig, user_data) == 128u,
                   "BineVkSwapchainConfig::user_data must be at offset 128");

typedef struct BineVkSwapchainState {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkSurfaceKHR surface;
    BineGpuVkSwapchainKHR swapchain;
    BineGpuVkImage current_image;
    BineGpuVkImageView current_image_view;
    BineGpuVkSemaphore current_acquired_semaphore;
    BineGpuVkSemaphore current_present_ready_semaphore;
    uint32_t width;
    uint32_t height;
    uint32_t extent_width;
    uint32_t extent_height;
    uint32_t sdr_format;
    uint32_t sdr_color_space;
    uint32_t present_mode;
    uint32_t image_count;
    uint32_t image_index;
    uint32_t frame_index;
    uint8_t is_presentable;
    uint8_t supports_hdr;
    uint8_t use_hdr;
    uint8_t needs_recreation;
    uint32_t reserved;
} BineVkSwapchainState;

BINE_STATIC_ASSERT(sizeof(BineVkSwapchainState) == 104u,
                   "BineVkSwapchainState must be 104 bytes");
BINE_STATIC_ASSERT(offsetof(BineVkSwapchainState, width) == 56u,
                   "BineVkSwapchainState::width must be at offset 56");
BINE_STATIC_ASSERT(offsetof(BineVkSwapchainState, is_presentable) == 96u,
                   "BineVkSwapchainState::is_presentable must be at offset 96");

/* C99 function pointer typedefs for `BineGpuVulkanApi`. */
typedef uint32_t (*BineVkNvEmulationModeFn)(void);
typedef int32_t (*BineVkNvEmulationEnabledFn)(void);
typedef int32_t (*BineVkNvEmulationBarycentricsKeptFn)(void);
typedef int32_t (*BineVkNvEmulationExtMissingFn)(const char *ext_name);

typedef int32_t (*BineVkCreateStandaloneInstanceFn)(
    const BineVkInstanceConfig *config, BineGpuVkInstance *out_instance,
    BineGpuPFN_vkGetInstanceProcAddr *out_get_instance_proc_addr);
typedef void (*BineVkDestroyStandaloneInstanceFn)(BineGpuVkInstance instance);
typedef int32_t (*BineVkCreateWindowSurfaceFn)(BineGpuVkInstance instance,
                                               const BineVkWindowSurfaceDesc *surface_desc,
                                               BineGpuVkSurfaceKHR *out_surface);
typedef int32_t (*BineVkCreateDebugMessengerFn)(BineGpuVkInstance instance,
                                                const BineLogSink *log_sink,
                                                uint64_t *out_messenger_handle);
typedef void (*BineVkDestroyDebugMessengerFn)(BineGpuVkInstance instance,
                                              uint64_t messenger_handle);
typedef int32_t (*BineVkSetObjectNameFn)(BineGpuVkDevice device, int32_t vk_object_type,
                                         uint64_t object_handle, const char *name);
typedef int32_t (*BineVkCompileSpvFn)(BineGpuVkDevice device, const uint32_t *code_words,
                                      size_t word_count, BineGpuVkShaderModule *out_module);

typedef int32_t (*BineVkInstanceCreateFn)(const BineVkInstanceConfig *config,
                                          BineVkInstanceHandle *out_instance,
                                          BineVkDeviceCaps *out_caps);
typedef int32_t (*BineVkInstanceWrapExternalFn)(const BineVkExternalDeviceDesc *desc,
                                                const BineVkInstanceConfig *optional_config,
                                                BineVkInstanceHandle *out_instance,
                                                BineVkDeviceCaps *out_caps);
typedef void (*BineVkInstanceDestroyFn)(BineVkInstanceHandle instance);
typedef int32_t (*BineVkInstanceGetCapsFn)(BineVkInstanceHandle instance,
                                           BineVkDeviceCaps *out_caps);
typedef int32_t (*BineVkInstanceCopyVkStructsFn)(BineVkInstanceHandle instance,
                                                 void *out_vk_props, size_t vk_props_size,
                                                 void *out_vk_mem_props, size_t vk_mem_props_size,
                                                 void *out_vk12_props, size_t vk12_props_size);
typedef uint32_t (*BineVkInstanceForcedWaveSizeFn)(BineVkInstanceHandle instance,
                                                   uint32_t vk_shader_stage_bit);
typedef int32_t (*BineVkInstanceForcesComputeWave64Fn)(BineVkInstanceHandle instance,
                                                       uint64_t program_hash);
typedef uint32_t (*BineVkInstanceComputeSubgroupSizeFn)(BineVkInstanceHandle instance,
                                                        uint64_t program_hash);
typedef uint32_t (*BineVkInstanceRequiredSubgroupStagesStrFn)(BineVkInstanceHandle instance,
                                                              char *out_buf, uint32_t buf_cap);
typedef uint64_t (*BineVkInstanceGetDeviceMemoryUsageFn)(BineVkInstanceHandle instance);
typedef uint64_t (*BineVkInstanceGetDeviceMemoryBudgetNowFn)(BineVkInstanceHandle instance);
typedef void (*BineVkVmaDeviceUsageFn)(BineVkInstanceHandle instance, uint64_t *out_block_bytes,
                                       uint64_t *out_allocation_bytes);
typedef void (*BineVkVmaDeviceBudgetFn)(BineVkInstanceHandle instance, uint64_t *out_usage_bytes,
                                        uint64_t *out_budget_bytes);
typedef int32_t (*BineVkInstanceIsFormatSupportedFn)(BineVkInstanceHandle instance,
                                                     uint32_t vk_format,
                                                     uint64_t format_feature_flags2);
typedef uint32_t (*BineVkInstanceGetSupportedFormatFn)(BineVkInstanceHandle instance,
                                                       uint32_t vk_format,
                                                       uint64_t format_feature_flags2);
typedef int32_t (*BineVkInstanceGetImageFormatPropsFn)(BineVkInstanceHandle instance,
                                                       const BineVkImageFormatQuery *query,
                                                       BineVkImageFormatResult *out_result);
typedef void (*BineVkInstanceLockAsyncComputeFn)(BineVkInstanceHandle instance);
typedef void (*BineVkInstanceUnlockAsyncComputeFn)(BineVkInstanceHandle instance);

typedef int32_t (*BineVkTimelineCreateFn)(BineVkInstanceHandle instance,
                                          const BineVkTimelineConfig *config,
                                          BineVkTimelineHandle *out_timeline,
                                          BineVkTimelineSharedState **out_shared_state);
typedef void (*BineVkTimelineDestroyFn)(BineVkTimelineHandle timeline);
typedef BineVkTimelineSharedState *(*BineVkTimelineGetSharedStateFn)(BineVkTimelineHandle timeline);
typedef void (*BineVkTimelineRefreshFn)(BineVkTimelineHandle timeline);
typedef void (*BineVkTimelineWaitFn)(BineVkTimelineHandle timeline, uint64_t tick);

typedef int32_t (*BineVkCommandPoolCreateFn)(BineVkInstanceHandle instance,
                                             BineVkTimelineHandle timeline,
                                             BineVkCommandPoolHandle *out_pool);
typedef void (*BineVkCommandPoolDestroyFn)(BineVkCommandPoolHandle pool);
typedef BineGpuVkCommandBuffer (*BineVkCommandPoolCommitFn)(BineVkCommandPoolHandle pool);

typedef int32_t (*BineVkSecondaryCommandPoolCreateFn)(BineVkInstanceHandle instance,
                                                      BineVkTimelineHandle timeline,
                                                      BineVkSecondaryCommandPoolHandle *out_pool);
typedef void (*BineVkSecondaryCommandPoolDestroyFn)(BineVkSecondaryCommandPoolHandle pool);
typedef BineGpuVkCommandBuffer (*BineVkSecondaryCommandPoolCommitFn)(
    BineVkSecondaryCommandPoolHandle pool);
typedef void (*BineVkSecondaryCommandPoolReleaseFn)(BineVkSecondaryCommandPoolHandle pool,
                                                    BineGpuVkCommandBuffer buffer);

typedef int32_t (*BineVkDescriptorHeapCreateFn)(BineVkInstanceHandle instance,
                                                BineVkTimelineHandle timeline,
                                                const BineVkDescriptorPoolSize *sizes,
                                                uint32_t size_count, uint32_t max_sets_per_pool,
                                                BineVkDescriptorHeapHandle *out_heap);
typedef void (*BineVkDescriptorHeapDestroyFn)(BineVkDescriptorHeapHandle heap);
typedef BineGpuVkDescriptorSet (*BineVkDescriptorHeapCommitFn)(
    BineVkDescriptorHeapHandle heap, BineGpuVkDescriptorSetLayout layout);

typedef int32_t (*BineVkStagingPoolCreateFn)(BineVkInstanceHandle instance,
                                             const BineVkStagingPoolConfig *config,
                                             BineVkStagingPoolHandle *out_pool);
typedef void (*BineVkStagingPoolDestroyFn)(BineVkStagingPoolHandle pool);
typedef int32_t (*BineVkStagingPoolRequestFn)(BineVkStagingPoolHandle pool, uint64_t byte_size,
                                              uint32_t memory_type, uint64_t alignment,
                                              int32_t deferred, BineVkStagingSlice *out_slice);
typedef void (*BineVkStagingPoolFreeDeferredFn)(BineVkStagingPoolHandle pool,
                                                const BineVkStagingSlice *slice);
typedef void (*BineVkStagingPoolTickFrameFn)(BineVkStagingPoolHandle pool);
typedef void (*BineVkStagingPoolFlushSliceFn)(BineVkStagingPoolHandle pool,
                                              const BineVkStagingSlice *slice);
typedef void (*BineVkStagingPoolInvalidateSliceFn)(BineVkStagingPoolHandle pool,
                                                   const BineVkStagingSlice *slice);

typedef int32_t (*BineVkSwapchainCreateFn)(BineVkInstanceHandle instance,
                                           const BineVkSwapchainConfig *config,
                                           BineVkSwapchainHandle *out_swapchain,
                                           const BineVkSwapchainState **out_state);
typedef void (*BineVkSwapchainDestroyFn)(BineVkSwapchainHandle swapchain);
typedef const BineVkSwapchainState *(*BineVkSwapchainGetStateFn)(BineVkSwapchainHandle swapchain);
typedef int32_t (*BineVkSwapchainAcquireNextImageFn)(BineVkSwapchainHandle swapchain);
typedef int32_t (*BineVkSwapchainPresentFn)(BineVkSwapchainHandle swapchain, uint64_t present_id);
typedef void (*BineVkSwapchainRecreateFn)(BineVkSwapchainHandle swapchain, uint32_t new_width,
                                          uint32_t new_height);
typedef void (*BineVkSwapchainSetHdrFn)(BineVkSwapchainHandle swapchain, int32_t enable_hdr);

typedef int32_t (*BineVkAccessTrackerCreateFn)(BineVkAccessTrackerHandle *out_tracker);
typedef void (*BineVkAccessTrackerDestroyFn)(BineVkAccessTrackerHandle tracker);
typedef int32_t (*BineVkAccessTrackerOverlapsFn)(BineVkAccessTrackerHandle tracker,
                                                 uint64_t resource, uint64_t first, uint64_t last,
                                                 uint32_t kind);
typedef void (*BineVkAccessTrackerInsertFn)(BineVkAccessTrackerHandle tracker, uint64_t resource,
                                            uint64_t first, uint64_t last, uint32_t kind);
typedef void (*BineVkAccessTrackerClearFn)(BineVkAccessTrackerHandle tracker);
typedef int32_t (*BineVkAccessTrackerEmptyFn)(BineVkAccessTrackerHandle tracker);

/* Exported C99 vtable for the `bine/gpu/vulkan/` subsystem (64 entry points, 520 bytes). */
typedef struct BineGpuVulkanApi {
    uint32_t struct_size;
    uint32_t abi_version;

    /* NvEmulation */
    BINE_PTR_FIELD(BineVkNvEmulationModeFn, nv_emulation_mode);
    BINE_PTR_FIELD(BineVkNvEmulationEnabledFn, nv_emulation_enabled);
    BINE_PTR_FIELD(BineVkNvEmulationBarycentricsKeptFn, nv_emulation_barycentrics_kept);
    BINE_PTR_FIELD(BineVkNvEmulationExtMissingFn, nv_emulation_extension_missing);

    /* Platform, debug names, and SPIR-V modules */
    BINE_PTR_FIELD(BineVkCreateStandaloneInstanceFn, create_standalone_instance);
    BINE_PTR_FIELD(BineVkDestroyStandaloneInstanceFn, destroy_standalone_instance);
    BINE_PTR_FIELD(BineVkCreateWindowSurfaceFn, create_window_surface);
    BINE_PTR_FIELD(BineVkCreateDebugMessengerFn, create_debug_messenger);
    BINE_PTR_FIELD(BineVkDestroyDebugMessengerFn, destroy_debug_messenger);
    BINE_PTR_FIELD(BineVkSetObjectNameFn, set_object_name);
    BINE_PTR_FIELD(BineVkCompileSpvFn, compile_spv);

    /* Instance, device capabilities, formats, and VMA statistics */
    BINE_PTR_FIELD(BineVkInstanceCreateFn, instance_create);
    BINE_PTR_FIELD(BineVkInstanceWrapExternalFn, instance_wrap_external);
    BINE_PTR_FIELD(BineVkInstanceDestroyFn, instance_destroy);
    BINE_PTR_FIELD(BineVkInstanceGetCapsFn, instance_get_caps);
    BINE_PTR_FIELD(BineVkInstanceCopyVkStructsFn, instance_copy_vk_structs);
    BINE_PTR_FIELD(BineVkInstanceForcedWaveSizeFn, instance_forced_wave_size);
    BINE_PTR_FIELD(BineVkInstanceForcesComputeWave64Fn, instance_forces_compute_wave64);
    BINE_PTR_FIELD(BineVkInstanceComputeSubgroupSizeFn, instance_compute_subgroup_size);
    BINE_PTR_FIELD(BineVkInstanceRequiredSubgroupStagesStrFn,
                   instance_required_subgroup_stages_str);
    BINE_PTR_FIELD(BineVkInstanceGetDeviceMemoryUsageFn, instance_get_device_memory_usage);
    BINE_PTR_FIELD(BineVkInstanceGetDeviceMemoryBudgetNowFn, instance_get_device_memory_budget_now);
    BINE_PTR_FIELD(BineVkVmaDeviceUsageFn, vma_device_usage);
    BINE_PTR_FIELD(BineVkVmaDeviceBudgetFn, vma_device_budget);
    BINE_PTR_FIELD(BineVkInstanceIsFormatSupportedFn, instance_is_format_supported);
    BINE_PTR_FIELD(BineVkInstanceGetSupportedFormatFn, instance_get_supported_format);
    BINE_PTR_FIELD(BineVkInstanceGetImageFormatPropsFn, instance_get_image_format_properties);
    BINE_PTR_FIELD(BineVkInstanceLockAsyncComputeFn, instance_lock_async_compute);
    BINE_PTR_FIELD(BineVkInstanceUnlockAsyncComputeFn, instance_unlock_async_compute);

    /* Timeline semaphore */
    BINE_PTR_FIELD(BineVkTimelineCreateFn, timeline_create);
    BINE_PTR_FIELD(BineVkTimelineDestroyFn, timeline_destroy);
    BINE_PTR_FIELD(BineVkTimelineGetSharedStateFn, timeline_get_shared_state);
    BINE_PTR_FIELD(BineVkTimelineRefreshFn, timeline_refresh);
    BINE_PTR_FIELD(BineVkTimelineWaitFn, timeline_wait);

    /* Primary & secondary command buffer pools */
    BINE_PTR_FIELD(BineVkCommandPoolCreateFn, command_pool_create);
    BINE_PTR_FIELD(BineVkCommandPoolDestroyFn, command_pool_destroy);
    BINE_PTR_FIELD(BineVkCommandPoolCommitFn, command_pool_commit);
    BINE_PTR_FIELD(BineVkSecondaryCommandPoolCreateFn, secondary_command_pool_create);
    BINE_PTR_FIELD(BineVkSecondaryCommandPoolDestroyFn, secondary_command_pool_destroy);
    BINE_PTR_FIELD(BineVkSecondaryCommandPoolCommitFn, secondary_command_pool_commit);
    BINE_PTR_FIELD(BineVkSecondaryCommandPoolReleaseFn, secondary_command_pool_release);

    /* Batched descriptor set allocator */
    BINE_PTR_FIELD(BineVkDescriptorHeapCreateFn, descriptor_heap_create);
    BINE_PTR_FIELD(BineVkDescriptorHeapDestroyFn, descriptor_heap_destroy);
    BINE_PTR_FIELD(BineVkDescriptorHeapCommitFn, descriptor_heap_commit);

    /* Segmented & dedicated staging buffer pool */
    BINE_PTR_FIELD(BineVkStagingPoolCreateFn, staging_pool_create);
    BINE_PTR_FIELD(BineVkStagingPoolDestroyFn, staging_pool_destroy);
    BINE_PTR_FIELD(BineVkStagingPoolRequestFn, staging_pool_request);
    BINE_PTR_FIELD(BineVkStagingPoolFreeDeferredFn, staging_pool_free_deferred);
    BINE_PTR_FIELD(BineVkStagingPoolTickFrameFn, staging_pool_tick_frame);
    BINE_PTR_FIELD(BineVkStagingPoolFlushSliceFn, staging_pool_flush_slice);
    BINE_PTR_FIELD(BineVkStagingPoolInvalidateSliceFn, staging_pool_invalidate_slice);

    /* Window swapchain */
    BINE_PTR_FIELD(BineVkSwapchainCreateFn, swapchain_create);
    BINE_PTR_FIELD(BineVkSwapchainDestroyFn, swapchain_destroy);
    BINE_PTR_FIELD(BineVkSwapchainGetStateFn, swapchain_get_state);
    BINE_PTR_FIELD(BineVkSwapchainAcquireNextImageFn, swapchain_acquire_next_image);
    BINE_PTR_FIELD(BineVkSwapchainPresentFn, swapchain_present);
    BINE_PTR_FIELD(BineVkSwapchainRecreateFn, swapchain_recreate);
    BINE_PTR_FIELD(BineVkSwapchainSetHdrFn, swapchain_set_hdr);

    /* Disjoint range hazard tracker */
    BINE_PTR_FIELD(BineVkAccessTrackerCreateFn, access_tracker_create);
    BINE_PTR_FIELD(BineVkAccessTrackerDestroyFn, access_tracker_destroy);
    BINE_PTR_FIELD(BineVkAccessTrackerOverlapsFn, access_tracker_overlaps);
    BINE_PTR_FIELD(BineVkAccessTrackerInsertFn, access_tracker_insert);
    BINE_PTR_FIELD(BineVkAccessTrackerClearFn, access_tracker_clear);
    BINE_PTR_FIELD(BineVkAccessTrackerEmptyFn, access_tracker_empty);
} BineGpuVulkanApi;

BINE_STATIC_ASSERT(sizeof(BineGpuVulkanApi) == 520u,
                   "BineGpuVulkanApi must be 520 bytes on 32-bit and 64-bit targets");
BINE_STATIC_ASSERT(offsetof(BineGpuVulkanApi, nv_emulation_mode) == 8u,
                   "BineGpuVulkanApi::nv_emulation_mode must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineGpuVulkanApi, access_tracker_empty) == 512u,
                   "BineGpuVulkanApi::access_tracker_empty must be at offset 512");

typedef const BineGpuVulkanApi *(*BineGpuVulkanGetApiFn)(void);

/* Entry point exported by `libbine_core.so` / `bine_core.dll`. */
const BineGpuVulkanApi *bine_gpu_vulkan_get_api(void);

/* --- C99 zero-dependency initializer helpers ------------------------------------------------ */

static inline void bine_vk_window_surface_desc_init(BineVkWindowSurfaceDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    desc->window_system_type = (uint32_t)BINE_VK_WINDOW_HEADLESS;
}

static inline void bine_vk_image_format_query_init(BineVkImageFormatQuery *query) {
    if (query == NULL) {
        return;
    }
    bine_base_zero(query, sizeof(*query));
    query->struct_size = (uint32_t)sizeof(*query);
    query->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline void bine_vk_image_format_result_init(BineVkImageFormatResult *res) {
    if (res == NULL) {
        return;
    }
    bine_base_zero(res, sizeof(*res));
    res->struct_size = (uint32_t)sizeof(*res);
    res->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline void bine_vk_instance_config_init(BineVkInstanceConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    cfg->device_index = -1;
    cfg->target_api_version = BINE_VK_TARGET_API_VERSION_1_3;
    cfg->window_system_type = (uint32_t)BINE_VK_WINDOW_HEADLESS;
    cfg->validation_core = 1u;
    cfg->nv_limits_mode = (uint32_t)BINE_VK_NV_LIMITS_AUTO;
    cfg->imitate_nvidia = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->unified_memory_override = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->anti_lag = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->readback_queue = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->async_compute_queue = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->robustness = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->bindless_wanted = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->gpl_wanted = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->multi_draw_wanted = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->shader_stats_wanted = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->guest_uncached = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->big_alloc_stacks = (int32_t)BINE_VK_TRISTATE_AUTO;
    cfg->descriptor_heap_wanted = (int32_t)BINE_VK_TRISTATE_AUTO;
}

static inline void bine_vk_external_device_desc_init(BineVkExternalDeviceDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    desc->subgroup_size = 64u;
    desc->non_coherent_atom_size = 64u;
}

static inline void bine_vk_device_caps_init(BineVkDeviceCaps *caps) {
    if (caps == NULL) {
        return;
    }
    bine_base_zero(caps, sizeof(*caps));
    caps->struct_size = (uint32_t)sizeof(*caps);
    caps->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    caps->graphics_family = BINE_VK_NO_QUEUE_FAMILY;
    caps->present_family = BINE_VK_NO_QUEUE_FAMILY;
    caps->readback_family = BINE_VK_NO_QUEUE_FAMILY;
    caps->compute_family = BINE_VK_NO_QUEUE_FAMILY;
}

static inline void bine_vk_timeline_config_init(BineVkTimelineConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    cfg->poll_interval_us = -1;
    cfg->watchdog_enabled = (int32_t)BINE_VK_TRISTATE_AUTO;
}

static inline void bine_vk_timeline_shared_state_init(BineVkTimelineSharedState *state) {
    if (state == NULL) {
        return;
    }
    bine_base_zero(state, sizeof(*state));
    state->struct_size = (uint32_t)sizeof(*state);
    state->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    state->current_tick = 1u;
}

static inline void bine_vk_staging_buffer_ops_init(BineVkStagingBufferOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline void bine_vk_staging_tick_ops_init(BineVkStagingTickOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline void bine_vk_staging_pool_config_init(BineVkStagingPoolConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    cfg->vram_idle_ttl_ms = -1;
}

static inline void bine_vk_staging_slice_init(BineVkStagingSlice *slice) {
    if (slice == NULL) {
        return;
    }
    bine_base_zero(slice, sizeof(*slice));
    slice->struct_size = (uint32_t)sizeof(*slice);
    slice->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline void bine_vk_swapchain_config_init(BineVkSwapchainConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
    bine_vk_window_surface_desc_init(&cfg->surface_desc);
    cfg->requested_present_mode = (uint32_t)BINE_VK_PRESENT_MODE_AUTO;
    cfg->nvidia_mailbox_override = (int32_t)BINE_VK_TRISTATE_AUTO;
}

static inline void bine_vk_swapchain_state_init(BineVkSwapchainState *state) {
    if (state == NULL) {
        return;
    }
    bine_base_zero(state, sizeof(*state));
    state->struct_size = (uint32_t)sizeof(*state);
    state->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline void bine_gpu_vulkan_api_init(BineGpuVulkanApi *api) {
    if (api == NULL) {
        return;
    }
    bine_base_zero(api, sizeof(*api));
    api->struct_size = (uint32_t)sizeof(*api);
    api->abi_version = BINE_GPU_VULKAN_ABI_VERSION;
}

static inline int bine_gpu_vulkan_api_usable(const BineGpuVulkanApi *api) {
    return api != NULL && api->struct_size >= sizeof(BineGpuVulkanApi) &&
           api->abi_version == BINE_GPU_VULKAN_ABI_VERSION && api->instance_create != NULL &&
           api->timeline_create != NULL && api->command_pool_create != NULL &&
           api->descriptor_heap_create != NULL && api->staging_pool_create != NULL &&
           api->swapchain_create != NULL && api->access_tracker_create != NULL;
}

BINE_EXTERN_C_END

#endif /* BINE_GPU_VULKAN_ABI_H */

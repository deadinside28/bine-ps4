/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 GPU Resources Core Backend ABI (`include/bine/gpu_resources_abi.h`).
 *
 * Platform-neutral, pure C99 ABI between `BineCore` (`libbine_core.so` / `bine_core.dll`)
 * and translation frontends, layers, or tools covering:
 *   - Memory coherence & tracking:
 *       * Cacheline-aligned shared atomic epoch & 64 KiB chunk digest table (`BineGpuChunkEpochSharedState`)
 *       * Reference-counted 4 KiB page protection & trap coalescer (`PageWatch`)
 *       * 4 MiB region CPU/GPU page-dirty bitmap & hot-page tracker (`DirtyTracker`)
 *       * Two-level lock-free 64 KiB / 1 MiB + 256 B granule GPU write-tick tables (`WriteTicks`)
 *   - GPU buffers (`VMA_IMPLEMENTATION` inside `BineCore`):
 *       * VMA-backed, external-memory, and sparse-residency `VkBuffer`s with POD state snapshot
 *         (`BineGpuBufferState`) for ~0 ns inline getters (`VkBuffer`, BDA, mapped ptr, size, flags)
 *       * 64-section timeline-gated host-visible ring buffer (`StreamBuffer`) + USWC store-buffer drain
 *       * BDA shader page-fault bitset compute scanner (`FaultBuffer` + `fault_scan.comp` SPIR-V)
 *   - GPU textures (`VMA_IMPLEMENTATION` inside `BineCore`):
 *       * Split-step VMA `HostImage` allocator, time/size-bounded recycle pool, and background
 *         shape-learning WDDM pre-allocator (`ImageSpares`) with POD `BineGpuHostImageState`
 *       * Image usage / mutable view-format planner (`ComputeImageSetup`), BC format-class checks,
 *         and subresource layout/access barrier coalescer (`ImageLayout` + DCC write-hazard fix)
 *       * `VkImageView` & `VkSampler` builders, MSAA/depth full-screen `ImageBlitter`, generic
 *         SPIR-V specialized push-descriptor `ComputeTiler`, 40-bit VA `ImageRegistry`, 256 KiB
 *         `RangeGenerations`, `ImageContent` pass transaction cells, `TextureViewTrace` hang
 *         tombstones, and XXH3-64 `.dds`/`.png` `TextureReplace` loader & hot-reload scanner.
 *
 * Self-contained C99 header: compiles standalone without `<vulkan/vulkan.h>` and interoperates
 * seamlessly with `<vulkan/vulkan.h>` in any include order (or when
 * `BINE_GPU_RESOURCES_ABI_INCLUDE_VULKAN` is defined). All structs are POD, start with
 * `struct_size` and `abi_version`, and use `BINE_PTR_FIELD` for 32/64-bit layout invariance.
 */
#ifndef BINE_GPU_RESOURCES_ABI_H
#define BINE_GPU_RESOURCES_ABI_H

#if defined(BINE_GPU_RESOURCES_ABI_INCLUDE_VULKAN) && !defined(BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN)
#define BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN 1
#endif

#include "base.h"
#include "gpu_vulkan_abi.h"

/* Additional non-dispatchable Vulkan handles used by GPU resources (8 bytes on 32-bit & 64-bit). */
#ifndef BINE_GPU_VK_SAMPLER_DEFINED
#define BINE_GPU_VK_SAMPLER_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkSampler_T *BineGpuVkSampler;
#else
typedef uint64_t BineGpuVkSampler;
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

#ifndef BINE_GPU_VK_PIPELINE_LAYOUT_DEFINED
#define BINE_GPU_VK_PIPELINE_LAYOUT_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkPipelineLayout_T *BineGpuVkPipelineLayout;
#else
typedef uint64_t BineGpuVkPipelineLayout;
#endif
#endif

#ifndef BINE_GPU_VK_FENCE_DEFINED
#define BINE_GPU_VK_FENCE_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkFence_T *BineGpuVkFence;
#else
typedef uint64_t BineGpuVkFence;
#endif
#endif

BINE_EXTERN_C_BEGIN

#define BINE_GPU_RESOURCES_ABI_VERSION 1u
#define BINE_GPU_RESOURCES_ENTRY_SYMBOL "bine_gpu_resources_get_api"
#define BINE_GPU_MAX_VIEW_FORMATS 4u
#define BINE_GPU_REGION_WORDS 16u

/* Opaque backend handles owned by `BineCore`. */
typedef struct BineGpuPageWatch_T *BineGpuPageWatchHandle;
typedef struct BineGpuDirtyTracker_T *BineGpuDirtyTrackerHandle;
typedef struct BineGpuWriteTicks_T *BineGpuWriteTicksHandle;
typedef struct BineGpuBuffer_T *BineGpuBufferHandle;
typedef struct BineGpuStreamBuffer_T *BineGpuStreamBufferHandle;
typedef struct BineGpuFaultBuffer_T *BineGpuFaultBufferHandle;
typedef struct BineGpuHostImage_T *BineGpuHostImageHandle;
typedef struct BineGpuImageLayout_T *BineGpuImageLayoutHandle;
typedef struct BineGpuImageView_T *BineGpuImageViewHandle;
typedef struct BineGpuSampler_T *BineGpuSamplerHandle;
typedef struct BineGpuBlitter_T *BineGpuBlitterHandle;
typedef struct BineGpuComputeTiler_T *BineGpuComputeTilerHandle;

/* --- Enumerations ----------------------------------------------------------------------------- */

typedef enum BineGpuMemoryType {
    BINE_GPU_MEM_DEVICE_LOCAL = 0,
    BINE_GPU_MEM_HOST_UNCACHED = 1,
    BINE_GPU_MEM_HOST_CACHED = 2,
    BINE_GPU_MEM_STREAM = 3,
    BINE_GPU_MEM_SPARSE = 4
} BineGpuMemoryType;

typedef enum BineGpuChunkEpochMode {
    BINE_GPU_CHUNK_EPOCH_OFF = 0,
    BINE_GPU_CHUNK_EPOCH_SHADOW = 1,
    BINE_GPU_CHUNK_EPOCH_ON = 2
} BineGpuChunkEpochMode;

typedef enum BineGpuReadbacksMode {
    BINE_GPU_READBACKS_DISABLED = 0,
    BINE_GPU_READBACKS_FAST = 1,
    BINE_GPU_READBACKS_PRECISE = 2
} BineGpuReadbacksMode;

typedef enum BineGpuPagePermFlags {
    BINE_GPU_PAGE_PERM_NONE = 0,
    BINE_GPU_PAGE_PERM_READ = 1,
    BINE_GPU_PAGE_PERM_WRITE = 2,
    BINE_GPU_PAGE_PERM_READ_WRITE = 3
} BineGpuPagePermFlags;

typedef enum BineGpuBlitKind {
    BINE_GPU_BLIT_DEPTH_FROM_COLOR = 0,
    BINE_GPU_BLIT_COPY = 1,
    BINE_GPU_BLIT_COPY_MSAA = 2
} BineGpuBlitKind;

/* --- Common Callback Typedefs ----------------------------------------------------------------- */

typedef void (*BineGpuRangeVisitorFn)(void *user_data, uint64_t address, uint64_t size);
typedef void (*BineGpuActionFn)(void *user_data);
typedef int32_t (*BineGpuTrapCoveredFn)(void *user_data, uint64_t address, uint64_t size);
typedef void (*BineGpuPageProtectFn)(void *user_data, uint64_t address, uint64_t size,
                                     uint32_t perm_flags);
typedef void (*BineGpuPageToggleFn)(void *user_data, uint64_t address, uint64_t size,
                                    uint32_t enable);

typedef uint64_t (*BineGpuCurrentTickFn)(void *user_data);
typedef int32_t (*BineGpuIsTickDoneFn)(void *user_data, uint64_t tick);
typedef void (*BineGpuWaitTickFn)(void *user_data, uint64_t tick);

typedef struct BineGpuTickOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuCurrentTickFn, current_tick);
    BINE_PTR_FIELD(BineGpuIsTickDoneFn, is_completed);
    BINE_PTR_FIELD(BineGpuWaitTickFn, wait_tick);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuTickOps;

BINE_STATIC_ASSERT(sizeof(BineGpuTickOps) == 40u, "BineGpuTickOps must be 40 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuTickOps, wait_tick) == 24u,
                   "BineGpuTickOps::wait_tick must be at offset 24");

static inline void bine_gpu_tick_ops_init(BineGpuTickOps *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

/* --- 1. Memory Coherence (`ChunkEpoch`, `PageWatch`, `DirtyTracker`, `WriteTicks`) ------------ */

typedef struct BineGpuChunkEpochConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t mode;                 /* BineGpuChunkEpochMode */
    uint32_t gate_enabled;         /* 1 = bracket runtime trap transitions */
    uint32_t untrapped_bump_cache; /* 1 = deduplicate repeated untrapped bumps */
    uint32_t register_host_hooks;  /* 1 = wire BineHost::SetChunkBump / SetTrapChangeBracket */
    uint64_t reserved0;
} BineGpuChunkEpochConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuChunkEpochConfig) == 32u,
                   "BineGpuChunkEpochConfig must be 32 bytes");

static inline void bine_gpu_chunk_epoch_config_init(BineGpuChunkEpochConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->mode = (uint32_t)BINE_GPU_CHUNK_EPOCH_ON;
    out->gate_enabled = 1u;
    out->untrapped_bump_cache = 1u;
    out->register_host_hooks = 1u;
}

typedef struct BineGpuChunkEpochOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(void *, user_data);
    BINE_PTR_FIELD(BineGpuTrapCoveredFn, is_trapped);
    BINE_PTR_FIELD(const uint64_t *, guest_submit_stamp);
} BineGpuChunkEpochOps;

BINE_STATIC_ASSERT(sizeof(BineGpuChunkEpochOps) == 32u,
                   "BineGpuChunkEpochOps must be 32 bytes");

static inline void bine_gpu_chunk_epoch_ops_init(BineGpuChunkEpochOps *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

/* Cacheline-aligned shared atomic block owned by `BineCore`.
 * Frontends may perform ~0 ns inline atomic loads/increments directly on `cpu_change_epoch`,
 * `table` (16M uint32_t slots), `gpu_write_epoch`, and `image_state_epoch`. */
typedef struct BINE_ALIGNAS(64) BineGpuChunkEpochSharedState {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t cpu_change_epoch;
    BINE_PTR_FIELD(uint32_t *, table);
    uint32_t mode;
    uint32_t gate_enabled;
    uint32_t trap_change_active;
    uint32_t trap_change_epoch;
    uint64_t gpu_write_epoch;
    uint64_t image_state_epoch;
    uint64_t reserved0;
} BineGpuChunkEpochSharedState;

BINE_STATIC_ASSERT(sizeof(BineGpuChunkEpochSharedState) == 64u,
                   "BineGpuChunkEpochSharedState must be 64 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuChunkEpochSharedState, cpu_change_epoch) == 8u,
                   "BineGpuChunkEpochSharedState::cpu_change_epoch must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineGpuChunkEpochSharedState, table) == 16u,
                   "BineGpuChunkEpochSharedState::table must be at offset 16");
BINE_STATIC_ASSERT(offsetof(BineGpuChunkEpochSharedState, gpu_write_epoch) == 40u,
                   "BineGpuChunkEpochSharedState::gpu_write_epoch must be at offset 40");

static inline void bine_gpu_chunk_epoch_shared_state_init(BineGpuChunkEpochSharedState *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->mode = (uint32_t)BINE_GPU_CHUNK_EPOCH_ON;
    out->gate_enabled = 1u;
    out->trap_change_epoch = 1u;
}

typedef struct BineGpuPageWatchConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t write_verify;       /* 1 = mprotect write-watched pages in addition to write-watch */
    int32_t image_traps_mode;    /* -1 = auto, 0 = off, 1 = on */
    uint32_t fast_writer_faults; /* 1 = enable fast writer fault handling flag */
    uint32_t reserved0;
} BineGpuPageWatchConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuPageWatchConfig) == 24u,
                   "BineGpuPageWatchConfig must be 24 bytes");

static inline void bine_gpu_page_watch_config_init(BineGpuPageWatchConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->image_traps_mode = -1;
    out->fast_writer_faults = 1u;
}

typedef struct BineGpuPageWatchOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(void *, user_data);
    BINE_PTR_FIELD(BineGpuPageProtectFn, on_protect);
    BINE_PTR_FIELD(BineGpuPageToggleFn, on_write_watch);
    BINE_PTR_FIELD(BineGpuPageToggleFn, on_image_trap);
} BineGpuPageWatchOps;

BINE_STATIC_ASSERT(sizeof(BineGpuPageWatchOps) == 40u,
                   "BineGpuPageWatchOps must be 40 bytes");

static inline void bine_gpu_page_watch_ops_init(BineGpuPageWatchOps *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuDirtyTrackerConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t readbacks_mode;         /* BineGpuReadbacksMode */
    uint32_t hot_pages_enabled;      /* 1 = leave frequently faulted pages dirty */
    uint32_t lock_free_upload_check; /* 1 = lock-free read check before region lock */
    uint32_t early_exit_enabled;     /* 1 = early exit when CPU bitmap clean */
    BINE_PTR_FIELD(uint64_t *, tracker_faults_counter);
    BINE_PTR_FIELD(uint64_t *, hot_pages_counter);
} BineGpuDirtyTrackerConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuDirtyTrackerConfig) == 40u,
                   "BineGpuDirtyTrackerConfig must be 40 bytes");

static inline void bine_gpu_dirty_tracker_config_init(BineGpuDirtyTrackerConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->readbacks_mode = (uint32_t)BINE_GPU_READBACKS_DISABLED;
    out->lock_free_upload_check = 1u;
    out->early_exit_enabled = 1u;
}

/* --- 2. GPU Buffers (`Buffer`, `StreamBuffer`, `FaultBuffer`) --------------------------------- */

typedef struct BineGpuBufferConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t cpu_addr;
    uint64_t size_bytes;
    uint64_t bda_dedicated_threshold;
    uint32_t memory_type;           /* BineGpuMemoryType */
    uint32_t usage_flags;           /* VkBufferUsageFlags; 0 = default AllFlags */
    uint32_t vram_only;             /* 1 = fail cleanly (!valid) if DEVICE_LOCAL unavailable */
    uint32_t external_handle_types; /* VkExternalMemoryHandleTypeFlags for SPARSE arenas */
    BINE_PTR_FIELD(const char *, debug_name);
    uint64_t reserved0;
} BineGpuBufferConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuBufferConfig) == 64u, "BineGpuBufferConfig must be 64 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuBufferConfig, debug_name) == 48u,
                   "BineGpuBufferConfig::debug_name must be at offset 48");

static inline void bine_gpu_buffer_config_init(BineGpuBufferConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->memory_type = (uint32_t)BINE_GPU_MEM_DEVICE_LOCAL;
}

typedef struct BineGpuExternalBufferConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t size_bytes;
    BineGpuVkDeviceMemory memory;
    uint32_t external_handle_types;
    uint32_t enable_bda_and_geometry_usages;
    BINE_PTR_FIELD(const char *, debug_name);
    uint64_t reserved0;
} BineGpuExternalBufferConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuExternalBufferConfig) == 48u,
                   "BineGpuExternalBufferConfig must be 48 bytes");

static inline void bine_gpu_external_buffer_config_init(BineGpuExternalBufferConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

/* POD mirror cached inline by frontend `Buffer` wrappers for ~0 ns hot-path getters. */
typedef struct BineGpuBufferState {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkBuffer vk_buffer;
    uint64_t device_address;
    BINE_PTR_FIELD(uint8_t *, mapped_data);
    uint64_t size_bytes;
    uint64_t alloc_bytes;
    uint64_t cpu_addr;
    uint32_t memory_type;
    uint8_t is_coherent;
    uint8_t is_host_cached;
    uint8_t is_device_local;
    uint8_t valid;
} BineGpuBufferState;

BINE_STATIC_ASSERT(sizeof(BineGpuBufferState) == 64u, "BineGpuBufferState must be 64 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuBufferState, vk_buffer) == 8u,
                   "BineGpuBufferState::vk_buffer must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineGpuBufferState, device_address) == 16u,
                   "BineGpuBufferState::device_address must be at offset 16");
BINE_STATIC_ASSERT(offsetof(BineGpuBufferState, mapped_data) == 24u,
                   "BineGpuBufferState::mapped_data must be at offset 24");

static inline void bine_gpu_buffer_state_init(BineGpuBufferState *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuStreamBufferConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t size_bytes;
    uint32_t memory_type;
    uint32_t reserved0;
    BineGpuTickOps tick_ops;
} BineGpuStreamBufferConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuStreamBufferConfig) == 64u,
                   "BineGpuStreamBufferConfig must be 64 bytes");

static inline void bine_gpu_stream_buffer_config_init(BineGpuStreamBufferConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->memory_type = (uint32_t)BINE_GPU_MEM_STREAM;
    bine_gpu_tick_ops_init(&out->tick_ops);
}

typedef struct BineGpuStreamMapResult {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(uint8_t *, mapped);
    uint64_t offset;
    uint64_t lap;
    uint64_t wait_ns;
    uint32_t waited;
    uint32_t wrapped;
    uint64_t last_tick;
} BineGpuStreamMapResult;

BINE_STATIC_ASSERT(sizeof(BineGpuStreamMapResult) == 56u,
                   "BineGpuStreamMapResult must be 56 bytes");

static inline void bine_gpu_stream_map_result_init(BineGpuStreamMapResult *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuFaultBufferConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t page_bits;
    uint32_t max_faults;
    uint64_t num_pages;
    uint64_t reserved0;
} BineGpuFaultBufferConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuFaultBufferConfig) == 32u,
                   "BineGpuFaultBufferConfig must be 32 bytes");

static inline void bine_gpu_fault_buffer_config_init(BineGpuFaultBufferConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->page_bits = 12u;
    out->max_faults = 1024u;
}

/* --- 3. GPU Textures (`HostImage`, `ImageSpares`, `ImageLayout`, `ImageView`, `Sampler`, ...) - */

typedef struct BineGpuImagePolicyConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vma_dedicated_bytes;
    uint64_t recycle_limit_bytes;
    uint64_t recycle_max_age_seconds;
    uint64_t slow_bind_log_us;
} BineGpuImagePolicyConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuImagePolicyConfig) == 40u,
                   "BineGpuImagePolicyConfig must be 40 bytes");

static inline void bine_gpu_image_policy_config_init(BineGpuImagePolicyConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->vma_dedicated_bytes = 4ull << 20;
    out->recycle_limit_bytes = 256ull << 20;
    out->recycle_max_age_seconds = 90ull;
}

typedef struct BineGpuImageSparesConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkDevice, explicit_device);
    BINE_PTR_FIELD(BineGpuVmaAllocator, explicit_allocator);
    uint64_t budget_bytes;
    uint64_t spares_cap_bytes; /* 0 = auto min(budget / 32, 128 MiB) */
    int32_t enabled;           /* -1 = platform default (on Win32), 0 = off, 1 = on */
    uint32_t reserved0;
    BINE_PTR_FIELD(const char *, shapes_cache_file);
    BINE_PTR_FIELD(const char *, shapes_seed_file);
} BineGpuImageSparesConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuImageSparesConfig) == 64u,
                   "BineGpuImageSparesConfig must be 64 bytes");

static inline void bine_gpu_image_spares_config_init(BineGpuImageSparesConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->enabled = -1;
}

typedef struct BineGpuHostImageConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuVkDevice, explicit_device);
    BINE_PTR_FIELD(BineGpuVmaAllocator, explicit_allocator);
    uint32_t flags;
    uint32_t image_type;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t samples;
    uint32_t tiling;
    uint32_t usage;
    uint32_t initial_layout;
    uint32_t recyclable;
    uint32_t view_format_count;
    uint32_t view_formats[BINE_GPU_MAX_VIEW_FORMATS];
} BineGpuHostImageConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuHostImageConfig) == 96u,
                   "BineGpuHostImageConfig must be 96 bytes");

static inline void bine_gpu_host_image_config_init(BineGpuHostImageConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->width = 1u;
    out->height = 1u;
    out->depth = 1u;
    out->mip_levels = 1u;
    out->array_layers = 1u;
    out->samples = 1u;
}

#define BINE_GPU_HOST_IMAGE_REUSED (1u << 0)

/* POD mirror cached inline by frontend `HostImage` wrappers for ~0 ns hot-path getters. */
typedef struct BineGpuHostImageState {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage vk_image;
    uint64_t size_bytes;
    uint32_t format;
    uint32_t flags;
    uint32_t usage;
    uint32_t view_format_count;
    uint32_t view_formats[BINE_GPU_MAX_VIEW_FORMATS];
} BineGpuHostImageState;

BINE_STATIC_ASSERT(sizeof(BineGpuHostImageState) == 56u,
                   "BineGpuHostImageState must be 56 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuHostImageState, vk_image) == 8u,
                   "BineGpuHostImageState::vk_image must be at offset 8");

static inline void bine_gpu_host_image_state_init(BineGpuHostImageState *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuImageSetupQuery {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t resolved_format;
    uint8_t is_depth;
    uint8_t is_block;
    uint8_t is_volume;
    uint8_t dcc_rt;
    uint8_t feedback_loop_supported;
    uint8_t view_2d_of_3d_supported;
    uint8_t block_texel_view_supported;
    uint8_t reserved0;
    uint32_t reserved1;
    uint64_t reserved2;
} BineGpuImageSetupQuery;

BINE_STATIC_ASSERT(sizeof(BineGpuImageSetupQuery) == 32u,
                   "BineGpuImageSetupQuery must be 32 bytes");

static inline void bine_gpu_image_setup_query_init(BineGpuImageSetupQuery *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuImageSetupResult {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t create_flags;
    uint32_t usage_flags;
    uint32_t view_format_count;
    uint32_t reserved0;
    uint32_t view_formats[BINE_GPU_MAX_VIEW_FORMATS];
} BineGpuImageSetupResult;

BINE_STATIC_ASSERT(sizeof(BineGpuImageSetupResult) == 40u,
                   "BineGpuImageSetupResult must be 40 bytes");

static inline void bine_gpu_image_setup_result_init(BineGpuImageSetupResult *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuSubresourceRange {
    uint32_t base_level;
    uint32_t level_count;
    uint32_t base_layer;
    uint32_t layer_count;
} BineGpuSubresourceRange;

BINE_STATIC_ASSERT(sizeof(BineGpuSubresourceRange) == 16u,
                   "BineGpuSubresourceRange must be 16 bytes");

typedef struct BineGpuImageBarrier {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    uint64_t src_stage_mask;
    uint64_t src_access_mask;
    uint64_t dst_stage_mask;
    uint64_t dst_access_mask;
    int32_t old_layout;
    int32_t new_layout;
    uint32_t aspect_mask;
    uint32_t base_mip_level;
    uint32_t level_count;
    uint32_t base_array_layer;
    uint32_t layer_count;
    uint32_t reserved0;
} BineGpuImageBarrier;

BINE_STATIC_ASSERT(sizeof(BineGpuImageBarrier) == 80u,
                   "BineGpuImageBarrier must be 80 bytes");

static inline void bine_gpu_image_barrier_init(BineGpuImageBarrier *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuImageLayoutConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t aspect_mask;
    int32_t initial_layout;
    uint64_t initial_stage_mask;
    uint64_t initial_access_mask;
} BineGpuImageLayoutConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuImageLayoutConfig) == 40u,
                   "BineGpuImageLayoutConfig must be 40 bytes");

static inline void bine_gpu_image_layout_config_init(BineGpuImageLayoutConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->mip_levels = 1u;
    out->array_layers = 1u;
    out->aspect_mask = 1u;            /* VK_IMAGE_ASPECT_COLOR_BIT */
    out->initial_stage_mask = 0x10000ull; /* VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT */
}

typedef struct BineGpuImageViewConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImage image;
    uint64_t format_features;
    uint32_t view_type;
    uint32_t format;
    uint32_t aspect_mask;
    uint32_t image_usage;
    uint32_t base_mip_level;
    uint32_t level_count;
    uint32_t base_array_layer;
    uint32_t layer_count;
    uint32_t swizzle_r;
    uint32_t swizzle_g;
    uint32_t swizzle_b;
    uint32_t swizzle_a;
    uint32_t min_lod_fixed_4_8;
    uint32_t is_storage;
    BINE_PTR_FIELD(const char *, debug_name);
} BineGpuImageViewConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuImageViewConfig) == 88u,
                   "BineGpuImageViewConfig must be 88 bytes");

static inline void bine_gpu_image_view_config_init(BineGpuImageViewConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->aspect_mask = 1u;
    out->level_count = 1u;
    out->layer_count = 1u;
}

typedef struct BineGpuImageViewState {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkImageView vk_image_view;
    uint32_t actual_format;
    uint32_t aspect_mask;
    uint64_t reserved0;
} BineGpuImageViewState;

BINE_STATIC_ASSERT(sizeof(BineGpuImageViewState) == 32u,
                   "BineGpuImageViewState must be 32 bytes");

static inline void bine_gpu_image_view_state_init(BineGpuImageViewState *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuSamplerConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t mag_filter;
    uint32_t min_filter;
    uint32_t mipmap_mode;
    uint32_t address_mode_u;
    uint32_t address_mode_v;
    uint32_t address_mode_w;
    float mip_lod_bias;
    float max_anisotropy;
    uint32_t anisotropy_enable;
    uint32_t compare_enable;
    uint32_t compare_op;
    float min_lod;
    float max_lod;
    uint32_t border_color;
    float custom_border_rgba[4];
} BineGpuSamplerConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuSamplerConfig) == 80u,
                   "BineGpuSamplerConfig must be 80 bytes");

static inline void bine_gpu_sampler_config_init(BineGpuSamplerConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->max_anisotropy = 1.0f;
}

typedef struct BineGpuComputeTilerDispatch {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t pipeline_key;
    BINE_PTR_FIELD(const uint32_t *, spv_words);
    uint64_t spv_word_count;
    BINE_PTR_FIELD(const uint32_t *, spec_constants);
    uint32_t spec_constant_count;
    uint32_t group_count_x;
    BineGpuVkBuffer tiled_buffer;
    uint64_t tiled_offset;
    uint64_t tiled_range;
    BineGpuVkBuffer linear_buffer;
    uint64_t linear_offset;
    uint64_t linear_range;
    BineGpuVkBuffer levels_ubo_buffer;
    uint64_t levels_ubo_offset;
    uint64_t levels_ubo_range;
    BINE_PTR_FIELD(const char *, debug_name);
} BineGpuComputeTilerDispatch;

BINE_STATIC_ASSERT(sizeof(BineGpuComputeTilerDispatch) == 128u,
                   "BineGpuComputeTilerDispatch must be 128 bytes");

static inline void bine_gpu_compute_tiler_dispatch_init(BineGpuComputeTilerDispatch *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuViewTraceInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t view;
    uint64_t image_uid;
    uint64_t address;
    uint64_t htile;
    uint64_t cmask;
    uint64_t fmask;
    uint32_t guest_size;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t usage;
    uint32_t samples;
    uint32_t created_pass;
} BineGpuViewTraceInfo;

BINE_STATIC_ASSERT(sizeof(BineGpuViewTraceInfo) == 88u,
                   "BineGpuViewTraceInfo must be 88 bytes");

static inline void bine_gpu_view_trace_info_init(BineGpuViewTraceInfo *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->samples = 1u;
}

typedef struct BineGpuViewTraceLookup {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuViewTraceInfo info;
    uint8_t known;
    uint8_t freed;
    uint8_t reused;
    uint8_t reserved0;
    uint32_t age;
    uint32_t freed_age;
    uint32_t previous_freed_age;
} BineGpuViewTraceLookup;

BINE_STATIC_ASSERT(sizeof(BineGpuViewTraceLookup) == 112u,
                   "BineGpuViewTraceLookup must be 112 bytes");

static inline void bine_gpu_view_trace_lookup_init(BineGpuViewTraceLookup *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    bine_gpu_view_trace_info_init(&out->info);
}

typedef struct BineGpuTexReplaceConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t replace_enabled; /* -1 = auto (on when roots exist), 0 = off, 1 = on */
    uint32_t dump_enabled;
    BINE_PTR_FIELD(const char *, user_dir);
    BINE_PTR_FIELD(const char *, override_dir);
    BINE_PTR_FIELD(const char *const *, roots);
    uint32_t root_count;
    uint32_t reserved0;
} BineGpuTexReplaceConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuTexReplaceConfig) == 48u,
                   "BineGpuTexReplaceConfig must be 48 bytes");

static inline void bine_gpu_tex_replace_config_init(BineGpuTexReplaceConfig *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
    out->replace_enabled = -1;
}

typedef struct BineGpuTexReplaceKey {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t hash;
    uint64_t format;
    uint32_t width;
    uint32_t height;
} BineGpuTexReplaceKey;

BINE_STATIC_ASSERT(sizeof(BineGpuTexReplaceKey) == 32u,
                   "BineGpuTexReplaceKey must be 32 bytes");

static inline void bine_gpu_tex_replace_key_init(BineGpuTexReplaceKey *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

typedef struct BineGpuReplacedMipSlice {
    BINE_PTR_FIELD(const uint8_t *, data);
    uint64_t size;
} BineGpuReplacedMipSlice;

BINE_STATIC_ASSERT(sizeof(BineGpuReplacedMipSlice) == 16u,
                   "BineGpuReplacedMipSlice must be 16 bytes");

typedef struct BineGpuReplacedTextureView {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const void *, handle);
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t levels;
    uint64_t total_bytes;
    uint32_t from_png;
    uint32_t reserved0;
    BINE_PTR_FIELD(const char *, path);
    BINE_PTR_FIELD(const BineGpuReplacedMipSlice *, mips);
} BineGpuReplacedTextureView;

BINE_STATIC_ASSERT(sizeof(BineGpuReplacedTextureView) == 64u,
                   "BineGpuReplacedTextureView must be 64 bytes");

static inline void bine_gpu_replaced_texture_view_init(BineGpuReplacedTextureView *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

/* --- Function Pointer Typedefs ---------------------------------------------------------------- */

/* 1. Memory Coherence */
typedef int32_t (*BineGpuChunkEpochInitFn)(const BineGpuChunkEpochConfig *config,
                                           const BineGpuChunkEpochOps *ops,
                                           BineGpuChunkEpochSharedState **out_shared);
typedef BineGpuChunkEpochSharedState *(*BineGpuChunkEpochGetSharedFn)(void);
typedef void (*BineGpuChunkEpochBumpFn)(uint64_t address, uint64_t size);
typedef int32_t (*BineGpuChunkEpochIsTrappedFn)(uint64_t address, uint64_t size);
typedef void (*BineGpuChunkEpochBeginTrapChangeFn)(void);
typedef void (*BineGpuChunkEpochEndTrapChangeFn)(void);

typedef int32_t (*BineGpuPageWatchCreateFn)(const BineGpuPageWatchConfig *config,
                                            const BineGpuPageWatchOps *ops,
                                            BineGpuPageWatchHandle *out_watch);
typedef void (*BineGpuPageWatchDestroyFn)(BineGpuPageWatchHandle watch);
typedef void (*BineGpuPageWatchImageFn)(BineGpuPageWatchHandle watch, uint64_t address,
                                        uint64_t size, int32_t enable);
typedef void (*BineGpuPageWatchRegionFn)(BineGpuPageWatchHandle watch, uint64_t region_base,
                                         const uint64_t *mask_words_16, int32_t enable,
                                         int32_t for_reads);
typedef uint32_t (*BineGpuPageWatchQueryPageFn)(BineGpuPageWatchHandle watch, uint64_t address);

typedef int32_t (*BineGpuDirtyTrackerCreateFn)(BineGpuPageWatchHandle watch,
                                               const BineGpuDirtyTrackerConfig *config,
                                               BineGpuDirtyTrackerHandle *out_tracker);
typedef void (*BineGpuDirtyTrackerDestroyFn)(BineGpuDirtyTrackerHandle tracker);
typedef void (*BineGpuDirtyTrackerUpdateConfigFn)(BineGpuDirtyTrackerHandle tracker,
                                                  const BineGpuDirtyTrackerConfig *config);
typedef int32_t (*BineGpuDirtyTrackerIsModifiedFn)(BineGpuDirtyTrackerHandle tracker,
                                                   uint64_t address, uint64_t size,
                                                   int32_t gpu_side);
typedef void (*BineGpuDirtyTrackerChangeFn)(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                            uint64_t size, int32_t gpu_side, int32_t set_modified);
typedef void (*BineGpuDirtyTrackerExtendWriteFaultFn)(BineGpuDirtyTrackerHandle tracker,
                                                      uint64_t window_addr, uint64_t size);
typedef void (*BineGpuDirtyTrackerInvalidateFn)(BineGpuDirtyTrackerHandle tracker, uint64_t address,
                                                uint64_t size, BineGpuActionFn on_flush,
                                                void *user_data);
typedef void (*BineGpuDirtyTrackerForEachUploadFn)(BineGpuDirtyTrackerHandle tracker,
                                                   uint64_t address, uint64_t size,
                                                   int32_t is_written,
                                                   BineGpuRangeVisitorFn on_range,
                                                   BineGpuActionFn on_upload, void *user_data);
typedef void (*BineGpuDirtyTrackerForEachDownloadFn)(BineGpuDirtyTrackerHandle tracker,
                                                     uint64_t address, uint64_t size,
                                                     int32_t clear_modified,
                                                     BineGpuRangeVisitorFn on_range,
                                                     void *user_data);

typedef int32_t (*BineGpuWriteTicksCreateFn)(int32_t precise_granules,
                                             BineGpuWriteTicksHandle *out_ticks);
typedef void (*BineGpuWriteTicksDestroyFn)(BineGpuWriteTicksHandle ticks);
typedef void (*BineGpuWriteTicksNoteFn)(BineGpuWriteTicksHandle ticks, uint64_t address,
                                        uint64_t size, uint64_t tick);
typedef uint64_t (*BineGpuWriteTicksNewestFn)(BineGpuWriteTicksHandle ticks, uint64_t address,
                                              uint64_t size);

/* 2. GPU Buffers */
typedef void (*BineGpuDrainHostWriteCombineFn)(void);
typedef int32_t (*BineGpuBufferCreateFn)(BineVkInstanceHandle instance,
                                         const BineGpuBufferConfig *config,
                                         BineGpuBufferHandle *out_buffer,
                                         BineGpuBufferState *out_state);
typedef int32_t (*BineGpuBufferCreateExternalFn)(BineVkInstanceHandle instance,
                                                 const BineGpuExternalBufferConfig *config,
                                                 BineGpuBufferHandle *out_buffer,
                                                 BineGpuBufferState *out_state);
typedef void (*BineGpuBufferDestroyFn)(BineGpuBufferHandle buffer);
typedef int32_t (*BineGpuBufferGetStateFn)(BineGpuBufferHandle buffer,
                                           BineGpuBufferState *out_state);
typedef void (*BineGpuBufferFlushFn)(BineGpuBufferHandle buffer, uint64_t offset, uint64_t size);
typedef void (*BineGpuBufferInvalidateFn)(BineGpuBufferHandle buffer, uint64_t offset,
                                          uint64_t size);

typedef int32_t (*BineGpuStreamBufferCreateFn)(BineVkInstanceHandle instance,
                                               const BineGpuStreamBufferConfig *config,
                                               BineGpuStreamBufferHandle *out_stream,
                                               BineGpuBufferState *out_state);
typedef void (*BineGpuStreamBufferDestroyFn)(BineGpuStreamBufferHandle stream);
typedef int32_t (*BineGpuStreamBufferMapFn)(BineGpuStreamBufferHandle stream, uint64_t size,
                                            uint64_t alignment, int32_t allow_wait,
                                            BineGpuStreamMapResult *out_map);
typedef void (*BineGpuStreamBufferCommitFn)(BineGpuStreamBufferHandle stream);
typedef int32_t (*BineGpuStreamBufferReserveFn)(BineGpuStreamBufferHandle stream, uint64_t size,
                                                uint64_t alignment, int32_t allow_wait,
                                                BineGpuStreamMapResult *out_map);
typedef int32_t (*BineGpuStreamBufferTouchFn)(BineGpuStreamBufferHandle stream, uint64_t offset,
                                              uint64_t size, uint64_t expected_lap, uint64_t tick);
typedef void (*BineGpuStreamBufferGetCursorsFn)(BineGpuStreamBufferHandle stream,
                                                uint64_t *out_last_tick, uint64_t *out_lap);
typedef void (*BineGpuStreamBufferFlushFn)(BineGpuStreamBufferHandle stream, uint64_t offset,
                                           uint64_t size);
typedef void (*BineGpuStreamBufferInvalidateFn)(BineGpuStreamBufferHandle stream, uint64_t offset,
                                                uint64_t size);

typedef int32_t (*BineGpuFaultBufferCreateFn)(BineVkInstanceHandle instance,
                                              const BineGpuFaultBufferConfig *config,
                                              BineGpuFaultBufferHandle *out_fault,
                                              BineGpuBufferState *out_bits_state);
typedef void (*BineGpuFaultBufferDestroyFn)(BineGpuFaultBufferHandle fault);
typedef int32_t (*BineGpuFaultBufferBeginScanFn)(BineGpuFaultBufferHandle fault,
                                                 BineGpuVkCommandBuffer cmd, uint64_t current_tick,
                                                 uint32_t *out_slot, uint64_t *out_prior_tick);
typedef void (*BineGpuFaultBufferCollectSlotFn)(BineGpuFaultBufferHandle fault, uint32_t slot,
                                                BineGpuRangeVisitorFn on_range, void *user_data);

/* 3. GPU Textures */
typedef void (*BineGpuImageSetPolicyFn)(const BineGpuImagePolicyConfig *policy);
typedef void (*BineGpuImageTrimRecycledFn)(uint64_t keep_bytes);
typedef int32_t (*BineGpuImageSparesStartFn)(BineVkInstanceHandle instance,
                                             const BineGpuImageSparesConfig *config);
typedef void (*BineGpuImageSparesStopFn)(void);
typedef void (*BineGpuImageSparesTrimFn)(uint64_t keep_bytes);

typedef int32_t (*BineGpuHostImageCreateFn)(BineVkInstanceHandle instance,
                                            const BineGpuHostImageConfig *config,
                                            BineGpuHostImageHandle *out_image,
                                            BineGpuHostImageState *out_state);
typedef void (*BineGpuHostImageDestroyFn)(BineGpuHostImageHandle image);
typedef int32_t (*BineGpuHostImageGetStateFn)(BineGpuHostImageHandle image,
                                              BineGpuHostImageState *out_state);

typedef int32_t (*BineGpuComputeImageSetupFn)(const BineGpuImageSetupQuery *query,
                                              BineGpuImageSetupResult *out_setup);
typedef int32_t (*BineGpuIsFormatCompatibleFn)(uint32_t format_a, uint32_t format_b);

typedef int32_t (*BineGpuImageLayoutCreateFn)(const BineGpuImageLayoutConfig *config,
                                              BineGpuImageLayoutHandle *out_layout);
typedef int32_t (*BineGpuImageLayoutCloneFn)(BineGpuImageLayoutHandle src,
                                             BineGpuImageLayoutHandle *out_clone);
typedef void (*BineGpuImageLayoutDestroyFn)(BineGpuImageLayoutHandle layout);
typedef int32_t (*BineGpuImageLayoutWholeInStateFn)(BineGpuImageLayoutHandle layout,
                                                    int32_t expected_layout,
                                                    uint64_t expected_access,
                                                    uint64_t expected_stage);
typedef uint32_t (*BineGpuImageLayoutTransitionFn)(BineGpuImageLayoutHandle layout,
                                                   BineGpuVkImage vk_image, int32_t dst_layout,
                                                   uint64_t dst_access, uint64_t dst_stage,
                                                   const BineGpuSubresourceRange *optional_range,
                                                   int32_t dcc_barrier_fix,
                                                   BineGpuImageBarrier *out_barriers,
                                                   uint32_t max_barriers);

typedef int32_t (*BineGpuImageViewCreateFn)(BineVkInstanceHandle instance,
                                            const BineGpuImageViewConfig *config,
                                            BineGpuImageViewHandle *out_view,
                                            BineGpuImageViewState *out_state);
typedef void (*BineGpuImageViewDestroyFn)(BineGpuImageViewHandle view);

typedef int32_t (*BineGpuSamplerCreateFn)(BineVkInstanceHandle instance,
                                          const BineGpuSamplerConfig *config,
                                          BineGpuSamplerHandle *out_sampler,
                                          BineGpuVkSampler *out_vk_sampler);
typedef void (*BineGpuSamplerDestroyFn)(BineGpuSamplerHandle sampler);

typedef int32_t (*BineGpuBlitterCreateFn)(BineVkInstanceHandle instance,
                                          BineGpuBlitterHandle *out_blitter);
typedef void (*BineGpuBlitterDestroyFn)(BineGpuBlitterHandle blitter);
typedef int32_t (*BineGpuBlitterCreateTempViewFn)(BineGpuBlitterHandle blitter,
                                                  BineGpuVkImage image, uint32_t format,
                                                  uint32_t aspect_mask, uint32_t usage_mask,
                                                  BineGpuVkImageView *out_view);
typedef void (*BineGpuBlitterDestroyTempViewFn)(BineGpuBlitterHandle blitter,
                                                BineGpuVkImageView view);
typedef int32_t (*BineGpuBlitterRecordDrawFn)(BineGpuBlitterHandle blitter,
                                              BineGpuVkCommandBuffer cmd, uint32_t blit_kind,
                                              uint32_t num_samples, uint32_t target_format,
                                              BineGpuVkImageView src_view, uint32_t width,
                                              uint32_t height);

typedef int32_t (*BineGpuComputeTilerCreateFn)(BineVkInstanceHandle instance,
                                               BineGpuComputeTilerHandle *out_tiler);
typedef void (*BineGpuComputeTilerDestroyFn)(BineGpuComputeTilerHandle tiler);
typedef int32_t (*BineGpuComputeTilerRecordFn)(BineGpuComputeTilerHandle tiler,
                                               BineGpuVkCommandBuffer cmd,
                                               const BineGpuComputeTilerDispatch *dispatch);

typedef void (*BineGpuViewTraceSetEnabledFn)(int32_t enabled);
typedef int32_t (*BineGpuViewTraceIsEnabledFn)(void);
typedef uint32_t (*BineGpuViewTraceCurrentPassFn)(void);
typedef void (*BineGpuViewTraceNextPassFn)(void);
typedef void (*BineGpuViewTraceRegisterFn)(const BineGpuViewTraceInfo *info);
typedef void (*BineGpuViewTraceUnregisterFn)(uint64_t view_handle);
typedef int32_t (*BineGpuViewTraceLookupFn)(uint64_t view_handle,
                                            BineGpuViewTraceLookup *out_lookup);

typedef int32_t (*BineGpuTexReplaceInitFn)(const BineGpuTexReplaceConfig *config);
typedef int32_t (*BineGpuTexReplaceIsEnabledFn)(void);
typedef int32_t (*BineGpuTexReplaceIsDumpEnabledFn)(void);
typedef uint64_t (*BineGpuTexReplaceGenerationFn)(void);
typedef void (*BineGpuTexReplaceMakeKeyFn)(uint32_t format, uint32_t width, uint32_t height,
                                           const uint8_t *level0_bytes, uint64_t level0_size,
                                           BineGpuTexReplaceKey *out_key);
typedef uint32_t (*BineGpuTexReplaceFormatStemFn)(const BineGpuTexReplaceKey *key, char *out_buf,
                                                  uint32_t buf_capacity);
typedef int32_t (*BineGpuTexReplaceLookupFn)(const BineGpuTexReplaceKey *key,
                                             BineGpuReplacedTextureView *out_view);
typedef int32_t (*BineGpuTexReplaceLoadFileFn)(const char *file_path,
                                               BineGpuReplacedTextureView *out_view);
typedef void (*BineGpuTexReplaceReleaseViewFn)(const void *view_handle);
typedef void (*BineGpuTexReplacePollFn)(double now_seconds);
typedef int32_t (*BineGpuTexReplaceShouldDumpFn)(const char *stem);
typedef void (*BineGpuTexReplaceNoteRejectedFn)(const BineGpuTexReplaceKey *key, const char *why);
typedef int32_t (*BineGpuTexReplaceIsDdsDumpableFn)(uint32_t format, uint32_t width,
                                                    uint32_t height, uint32_t *out_level0_bytes);
typedef int32_t (*BineGpuTexReplaceWriteDdsFn)(const char *out_path, uint32_t format,
                                               uint32_t width, uint32_t height,
                                               const uint8_t *pixels, uint32_t byte_len);

/* --- Exported C99 Vtable (`BineGpuResourcesApi`) ---------------------------------------------- */

typedef struct BineGpuResourcesApi {
    uint32_t struct_size;
    uint32_t abi_version;

    /* 1. Memory Coherence (24 entrypoints) */
    BINE_PTR_FIELD(BineGpuChunkEpochInitFn, chunk_epoch_init);
    BINE_PTR_FIELD(BineGpuChunkEpochGetSharedFn, chunk_epoch_get_shared);
    BINE_PTR_FIELD(BineGpuChunkEpochBumpFn, chunk_epoch_bump);
    BINE_PTR_FIELD(BineGpuChunkEpochIsTrappedFn, chunk_epoch_is_trapped);
    BINE_PTR_FIELD(BineGpuChunkEpochBeginTrapChangeFn, chunk_epoch_begin_trap_change);
    BINE_PTR_FIELD(BineGpuChunkEpochEndTrapChangeFn, chunk_epoch_end_trap_change);

    BINE_PTR_FIELD(BineGpuPageWatchCreateFn, page_watch_create);
    BINE_PTR_FIELD(BineGpuPageWatchDestroyFn, page_watch_destroy);
    BINE_PTR_FIELD(BineGpuPageWatchImageFn, page_watch_image);
    BINE_PTR_FIELD(BineGpuPageWatchRegionFn, page_watch_region);
    BINE_PTR_FIELD(BineGpuPageWatchQueryPageFn, page_watch_query_page);

    BINE_PTR_FIELD(BineGpuDirtyTrackerCreateFn, dirty_tracker_create);
    BINE_PTR_FIELD(BineGpuDirtyTrackerDestroyFn, dirty_tracker_destroy);
    BINE_PTR_FIELD(BineGpuDirtyTrackerUpdateConfigFn, dirty_tracker_update_config);
    BINE_PTR_FIELD(BineGpuDirtyTrackerIsModifiedFn, dirty_tracker_is_modified);
    BINE_PTR_FIELD(BineGpuDirtyTrackerChangeFn, dirty_tracker_change);
    BINE_PTR_FIELD(BineGpuDirtyTrackerExtendWriteFaultFn, dirty_tracker_extend_write_fault);
    BINE_PTR_FIELD(BineGpuDirtyTrackerInvalidateFn, dirty_tracker_invalidate);
    BINE_PTR_FIELD(BineGpuDirtyTrackerForEachUploadFn, dirty_tracker_for_each_upload);
    BINE_PTR_FIELD(BineGpuDirtyTrackerForEachDownloadFn, dirty_tracker_for_each_download);

    BINE_PTR_FIELD(BineGpuWriteTicksCreateFn, write_ticks_create);
    BINE_PTR_FIELD(BineGpuWriteTicksDestroyFn, write_ticks_destroy);
    BINE_PTR_FIELD(BineGpuWriteTicksNoteFn, write_ticks_note);
    BINE_PTR_FIELD(BineGpuWriteTicksNewestFn, write_ticks_newest);

    /* 2. GPU Buffers (20 entrypoints) */
    BINE_PTR_FIELD(BineGpuDrainHostWriteCombineFn, drain_host_write_combine);
    BINE_PTR_FIELD(BineGpuBufferCreateFn, buffer_create);
    BINE_PTR_FIELD(BineGpuBufferCreateExternalFn, buffer_create_external);
    BINE_PTR_FIELD(BineGpuBufferDestroyFn, buffer_destroy);
    BINE_PTR_FIELD(BineGpuBufferGetStateFn, buffer_get_state);
    BINE_PTR_FIELD(BineGpuBufferFlushFn, buffer_flush);
    BINE_PTR_FIELD(BineGpuBufferInvalidateFn, buffer_invalidate);

    BINE_PTR_FIELD(BineGpuStreamBufferCreateFn, stream_buffer_create);
    BINE_PTR_FIELD(BineGpuStreamBufferDestroyFn, stream_buffer_destroy);
    BINE_PTR_FIELD(BineGpuStreamBufferMapFn, stream_buffer_map);
    BINE_PTR_FIELD(BineGpuStreamBufferCommitFn, stream_buffer_commit);
    BINE_PTR_FIELD(BineGpuStreamBufferReserveFn, stream_buffer_reserve);
    BINE_PTR_FIELD(BineGpuStreamBufferTouchFn, stream_buffer_touch);
    BINE_PTR_FIELD(BineGpuStreamBufferGetCursorsFn, stream_buffer_get_cursors);
    BINE_PTR_FIELD(BineGpuStreamBufferFlushFn, stream_buffer_flush);
    BINE_PTR_FIELD(BineGpuStreamBufferInvalidateFn, stream_buffer_invalidate);

    BINE_PTR_FIELD(BineGpuFaultBufferCreateFn, fault_buffer_create);
    BINE_PTR_FIELD(BineGpuFaultBufferDestroyFn, fault_buffer_destroy);
    BINE_PTR_FIELD(BineGpuFaultBufferBeginScanFn, fault_buffer_begin_scan);
    BINE_PTR_FIELD(BineGpuFaultBufferCollectSlotFn, fault_buffer_collect_slot);

    /* 3. GPU Textures (48 entrypoints) */
    BINE_PTR_FIELD(BineGpuImageSetPolicyFn, image_set_policy);
    BINE_PTR_FIELD(BineGpuImageTrimRecycledFn, image_trim_recycled);
    BINE_PTR_FIELD(BineGpuImageSparesStartFn, image_spares_start);
    BINE_PTR_FIELD(BineGpuImageSparesStopFn, image_spares_stop);
    BINE_PTR_FIELD(BineGpuImageSparesTrimFn, image_spares_trim);

    BINE_PTR_FIELD(BineGpuHostImageCreateFn, host_image_create);
    BINE_PTR_FIELD(BineGpuHostImageDestroyFn, host_image_destroy);
    BINE_PTR_FIELD(BineGpuHostImageGetStateFn, host_image_get_state);

    BINE_PTR_FIELD(BineGpuComputeImageSetupFn, compute_image_setup);
    BINE_PTR_FIELD(BineGpuIsFormatCompatibleFn, is_format_compatible);

    BINE_PTR_FIELD(BineGpuImageLayoutCreateFn, image_layout_create);
    BINE_PTR_FIELD(BineGpuImageLayoutCloneFn, image_layout_clone);
    BINE_PTR_FIELD(BineGpuImageLayoutDestroyFn, image_layout_destroy);
    BINE_PTR_FIELD(BineGpuImageLayoutWholeInStateFn, image_layout_whole_in_state);
    BINE_PTR_FIELD(BineGpuImageLayoutTransitionFn, image_layout_transition);

    BINE_PTR_FIELD(BineGpuImageViewCreateFn, image_view_create);
    BINE_PTR_FIELD(BineGpuImageViewDestroyFn, image_view_destroy);

    BINE_PTR_FIELD(BineGpuSamplerCreateFn, sampler_create);
    BINE_PTR_FIELD(BineGpuSamplerDestroyFn, sampler_destroy);

    BINE_PTR_FIELD(BineGpuBlitterCreateFn, blitter_create);
    BINE_PTR_FIELD(BineGpuBlitterDestroyFn, blitter_destroy);
    BINE_PTR_FIELD(BineGpuBlitterCreateTempViewFn, blitter_create_temp_view);
    BINE_PTR_FIELD(BineGpuBlitterDestroyTempViewFn, blitter_destroy_temp_view);
    BINE_PTR_FIELD(BineGpuBlitterRecordDrawFn, blitter_record_draw);

    BINE_PTR_FIELD(BineGpuComputeTilerCreateFn, compute_tiler_create);
    BINE_PTR_FIELD(BineGpuComputeTilerDestroyFn, compute_tiler_destroy);
    BINE_PTR_FIELD(BineGpuComputeTilerRecordFn, compute_tiler_record);

    BINE_PTR_FIELD(BineGpuViewTraceSetEnabledFn, view_trace_set_enabled);
    BINE_PTR_FIELD(BineGpuViewTraceIsEnabledFn, view_trace_is_enabled);
    BINE_PTR_FIELD(BineGpuViewTraceCurrentPassFn, view_trace_current_pass);
    BINE_PTR_FIELD(BineGpuViewTraceNextPassFn, view_trace_next_pass);
    BINE_PTR_FIELD(BineGpuViewTraceRegisterFn, view_trace_register);
    BINE_PTR_FIELD(BineGpuViewTraceUnregisterFn, view_trace_unregister);
    BINE_PTR_FIELD(BineGpuViewTraceLookupFn, view_trace_lookup);

    BINE_PTR_FIELD(BineGpuTexReplaceInitFn, tex_replace_init);
    BINE_PTR_FIELD(BineGpuTexReplaceIsEnabledFn, tex_replace_is_enabled);
    BINE_PTR_FIELD(BineGpuTexReplaceIsDumpEnabledFn, tex_replace_is_dump_enabled);
    BINE_PTR_FIELD(BineGpuTexReplaceGenerationFn, tex_replace_generation);
    BINE_PTR_FIELD(BineGpuTexReplaceMakeKeyFn, tex_replace_make_key);
    BINE_PTR_FIELD(BineGpuTexReplaceFormatStemFn, tex_replace_format_stem);
    BINE_PTR_FIELD(BineGpuTexReplaceLookupFn, tex_replace_lookup);
    BINE_PTR_FIELD(BineGpuTexReplaceLoadFileFn, tex_replace_load_file);
    BINE_PTR_FIELD(BineGpuTexReplaceReleaseViewFn, tex_replace_release_view);
    BINE_PTR_FIELD(BineGpuTexReplacePollFn, tex_replace_poll);
    BINE_PTR_FIELD(BineGpuTexReplaceShouldDumpFn, tex_replace_should_dump);
    BINE_PTR_FIELD(BineGpuTexReplaceNoteRejectedFn, tex_replace_note_rejected);
    BINE_PTR_FIELD(BineGpuTexReplaceIsDdsDumpableFn, tex_replace_is_dds_dumpable);
    BINE_PTR_FIELD(BineGpuTexReplaceWriteDdsFn, tex_replace_write_dds);
} BineGpuResourcesApi;

/* 8 + (24 + 20 + 48) * 8 = 8 + 92 * 8 = 744 bytes. */
BINE_STATIC_ASSERT(sizeof(BineGpuResourcesApi) == 744u,
                   "BineGpuResourcesApi must be 744 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuResourcesApi, drain_host_write_combine) == 200u,
                   "BineGpuResourcesApi::drain_host_write_combine must be at offset 200");
BINE_STATIC_ASSERT(offsetof(BineGpuResourcesApi, image_set_policy) == 360u,
                   "BineGpuResourcesApi::image_set_policy must be at offset 360");
BINE_STATIC_ASSERT(offsetof(BineGpuResourcesApi, tex_replace_write_dds) == 736u,
                   "BineGpuResourcesApi::tex_replace_write_dds must be at offset 736");

static inline void bine_gpu_resources_api_init(BineGpuResourcesApi *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RESOURCES_ABI_VERSION;
}

static inline int bine_gpu_resources_api_usable(const BineGpuResourcesApi *api) {
    if (!api) {
        return 0;
    }
    if (api->abi_version != BINE_GPU_RESOURCES_ABI_VERSION) {
        return 0;
    }
    if (api->struct_size < (uint32_t)sizeof(BineGpuResourcesApi)) {
        return 0;
    }
    return api->chunk_epoch_init != 0 && api->buffer_create != 0 && api->host_image_create != 0 &&
                   api->tex_replace_write_dds != 0
               ? 1
               : 0;
}

typedef const BineGpuResourcesApi *(*BineGpuResourcesGetApiFn)(void);

BINE_API_EXPORT const BineGpuResourcesApi *bine_gpu_resources_get_api(void);

BINE_EXTERN_C_END

#endif /* BINE_GPU_RESOURCES_ABI_H */

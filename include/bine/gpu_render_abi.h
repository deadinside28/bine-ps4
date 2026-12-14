/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 GPU Render Core Backend ABI (`include/bine/gpu_render_abi.h`).
 *
 * Platform-neutral, pure C99 ABI between `BineCore` (`libbine_core.so` / `bine_core.dll`)
 * and frontends, layers, or tools (`bine-ps4`, `bine-host`, `bine-replay`) covering:
 *   - Submission & queue synchronization:
 *       * Owner-tracking `SubmitMutex`, global `QueueMutex`, and `Scheduler` submit lock
 *       * `SubmitOrderGate` atomic timeline-tick + ordered-enqueue gate
 *       * Lock-free seqlock `PendingGpuLabelTable` & `SubmitCoalescer` boundary policy engine
 *       * `SubmitSync` queue-order / timeline-inversion ring & deadlock reporter
 *       * `LowLatency` (`VK_NV_low_latency2` NVIDIA Reflex + `VK_AMD_anti_lag` AMD Anti-Lag 2)
 *       * `DirectSubmitPool` 16-slot SPSC `bb:VkSubmit` submission/retirement engine, slice
 *         partitioning, and zero-allocation `SubmitLatencyTrace` percentile ring
 *       * `GameSecondaries` TLS-free per-thread Vulkan 1.3 secondary command-buffer capture
 *       * `Breadcrumbs` (`VK_AMD_buffer_marker` + `VK_EXT_device_fault` GPU hang locator)
 *   - Bindless set-1 descriptor indexing engine (`Bindless` + `IndexPool` + ~0 ns shared state)
 *   - `VK_EXT_graphics_pipeline_library` (`GplManager`, `GplPipelineStateCache`, `GplSpirvCache`)
 *     and async atomic `.tmp` `DiskBlobStore`
 *   - Platform-neutral `SchedulerCore` mechanics (`vkQueueSubmit2` + Reflex present ID +
 *     `SubmitSync` + `Breadcrumbs` device-lost integration, Vulkan 1.3 `VkRenderingInfo` dynamic
 *     rendering emitter, 64 KiB host-copy granule hazard table, submitted-tick watermark/waiters,
 *     and timeline-gated deferred / `bb:SchedOps` priority cleanup queues).
 *
 * Self-contained C99 header: compiles standalone without `<vulkan/vulkan.h>` and interoperates
 * seamlessly when `<vulkan/vulkan.h>` is included before or after this header (or when
 * `BINE_GPU_RENDER_ABI_INCLUDE_VULKAN` is defined). All structs are POD, start with
 * `struct_size` and `abi_version`, align 64-bit and `BINE_PTR_FIELD` members on 8-byte
 * boundaries, and share identical sizes and offsets across 32-bit and 64-bit targets.
 */
#ifndef BINE_GPU_RENDER_ABI_H
#define BINE_GPU_RENDER_ABI_H

#if defined(BINE_GPU_RENDER_ABI_INCLUDE_VULKAN) && !defined(BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN)
#define BINE_GPU_VULKAN_ABI_INCLUDE_VULKAN 1
#endif

#include "base.h"
#include "gpu_vulkan_abi.h"

#if defined(BINE_GPU_RENDER_ABI_INCLUDE_VULKAN) && !defined(VK_VERSION_1_0) && !defined(VULKAN_H_)
#include <vulkan/vulkan.h>
#endif

/* Non-dispatchable Vulkan handles (8 bytes on both 32-bit and 64-bit targets), guarded so
 * `gpu_resources_abi.h`, `gpu_upscale_abi.h`, and `gpu_render_abi.h` combine cleanly under
 * strict ISO C99 (`-std=c99 -pedantic -Werror`). */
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

#ifndef BINE_GPU_VK_PIPELINE_CACHE_DEFINED
#define BINE_GPU_VK_PIPELINE_CACHE_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkPipelineCache_T *BineGpuVkPipelineCache;
#else
typedef uint64_t BineGpuVkPipelineCache;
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

#ifndef BINE_GPU_VK_QUERY_POOL_DEFINED
#define BINE_GPU_VK_QUERY_POOL_DEFINED 1
#if BINE_IS_64BIT
typedef struct VkQueryPool_T *BineGpuVkQueryPool;
#else
typedef uint64_t BineGpuVkQueryPool;
#endif
#endif

BINE_EXTERN_C_BEGIN

#define BINE_GPU_RENDER_ABI_VERSION 1u
#define BINE_GPU_RENDER_ENTRY_SYMBOL "bine_gpu_render_get_api"

#define BINE_GPU_DIRECT_BATCH_POOL_SIZE 16u
#define BINE_GPU_DIRECT_SUBMIT_RING_SIZE 32u
#define BINE_GPU_LATENCY_BOUND_LOW_BURST 2u
#define BINE_GPU_LATENCY_METRIC_COUNT 10u
#define BINE_GPU_MAX_SUBMIT_SEMAPHORES 4u
#define BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS 8u
#define BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS 56u
#define BINE_GPU_CRUMB_MAX_READS 8u
#define BINE_GPU_BINDLESS_IMAGE_KIND_COUNT 17u
#define BINE_GPU_BINDLESS_INVALID_INDEX 0xFFFFFFFFu

/* Opaque backend handles owned by `BineCore` (`libbine_core.so`). */
typedef struct BineGpuSubmitMutexOpaque *BineGpuSubmitMutexHandle;
typedef struct BineGpuSubmitOrderOpaque *BineGpuSubmitOrderHandle;
typedef struct BineGpuLabelTableOpaque *BineGpuLabelTableHandle;
typedef struct BineGpuSubmitCoalescerOpaque *BineGpuSubmitCoalescerHandle;
typedef struct BineGpuDirectSubmitPoolOpaque *BineGpuDirectSubmitPoolHandle;
typedef struct BineGpuGplManagerOpaque *BineGpuGplManagerHandle;
typedef struct BineGpuGplPipelineCacheOpaque *BineGpuGplPipelineCacheHandle;
typedef struct BineGpuBlobStoreOpaque *BineGpuBlobStoreHandle;
typedef struct BineGpuSchedulerCoreOpaque *BineGpuSchedulerCoreHandle;

/* --- Common Callback Signatures --------------------------------------------------------------- */

typedef int32_t (*BineGpuRenderBoolQueryFn)(void *user_data);
typedef void (*BineGpuRenderVoidTaskFn)(void *user_data);
typedef void (*BineGpuRenderTickTaskFn)(void *user_data, uint64_t tick);
typedef void (*BineGpuRenderDestroyCtxFn)(void *user_data);
typedef void (*BineGpuRenderStatBumpFn)(void *user_data, uint32_t stat_kind, uint64_t delta);

/* --- Enumerations & Bitmasks ------------------------------------------------------------------ */

typedef enum BineGpuFlushAction {
    BINE_GPU_FLUSH_DEFER = 0,
    BINE_GPU_FLUSH_NOW   = 1
} BineGpuFlushAction;

typedef enum BineGpuFlushReason {
    BINE_GPU_FLUSH_REASON_NONE                  = 0,
    BINE_GPU_FLUSH_REASON_EXPLICIT_SYNC         = 1,
    BINE_GPU_FLUSH_REASON_MAX_UNITS             = 2,
    BINE_GPU_FLUSH_REASON_MAX_COALESCE_WINDOW   = 3,
    BINE_GPU_FLUSH_REASON_GPU_IDLE              = 4,
    BINE_GPU_FLUSH_REASON_GPU_DRAINING          = 5,
    BINE_GPU_FLUSH_REASON_CPU_OBSERVED_BOUNDARY = 6
} BineGpuFlushReason;

typedef enum BineGpuCpuBoundaryFlags {
    BINE_GPU_CPU_BOUNDARY_NONE               = 0u,
    BINE_GPU_CPU_BOUNDARY_PENDING_IRQ        = 1u << 0,
    BINE_GPU_CPU_BOUNDARY_GUEST_WAIT         = 1u << 1,
    BINE_GPU_CPU_BOUNDARY_SUBMIT_DONE        = 1u << 2,
    BINE_GPU_CPU_BOUNDARY_WAIT_REG_MEM_STALL = 1u << 3,
    BINE_GPU_CPU_BOUNDARY_CP_PAUSE           = 1u << 4
} BineGpuCpuBoundaryFlags;

typedef enum BineGpuBoundaryInputFlags {
    BINE_GPU_BOUNDARY_INPUT_NONE                  = 0u,
    BINE_GPU_BOUNDARY_INPUT_HAS_CPU_SIGNALS       = 1u << 0,
    BINE_GPU_BOUNDARY_INPUT_EXPLICIT_SYNC         = 1u << 1,
    BINE_GPU_BOUNDARY_INPUT_EOP_LATENCY_FLUSH     = 1u << 2,
    BINE_GPU_BOUNDARY_INPUT_CPU_OBSERVED_BOUNDARY = 1u << 3
} BineGpuBoundaryInputFlags;

typedef enum BineGpuSubmitKind {
    BINE_GPU_SUBMIT_KIND_GAME     = 0,
    BINE_GPU_SUBMIT_KIND_PRESENT  = 1,
    BINE_GPU_SUBMIT_KIND_READBACK = 2,
    BINE_GPU_SUBMIT_KIND_FRAMEGEN = 3
} BineGpuSubmitKind;

typedef enum BineGpuLowLatencyBackend {
    BINE_GPU_LOW_LATENCY_NONE     = 0,
    BINE_GPU_LOW_LATENCY_REFLEX   = 1,
    BINE_GPU_LOW_LATENCY_ANTI_LAG = 2
} BineGpuLowLatencyBackend;

typedef enum BineGpuLatencyMetric {
    BINE_GPU_LATENCY_RING_QUEUE       = 0,
    BINE_GPU_LATENCY_WAIT_COPY        = 1,
    BINE_GPU_LATENCY_SUBMIT_LOCK      = 2,
    BINE_GPU_LATENCY_VK_SUBMIT        = 3,
    BINE_GPU_LATENCY_SUBMIT_TO_NOTIFY = 4,
    BINE_GPU_LATENCY_WSI_ACQUIRE      = 5,
    BINE_GPU_LATENCY_WAIT_SUBMITTED   = 6,
    BINE_GPU_LATENCY_WAIT_FRAME_POOL  = 7,
    BINE_GPU_LATENCY_WSI_PRESENT      = 8,
    BINE_GPU_LATENCY_INTER_SUBMIT_GAP = 9
} BineGpuLatencyMetric;

typedef enum BineGpuDirectModeFlags {
    BINE_GPU_DIRECT_MODE_NONE           = 0u,
    BINE_GPU_DIRECT_MODE_ENABLED        = 1u << 0,
    BINE_GPU_DIRECT_MODE_COALESCE_MULTI = 1u << 1,
    BINE_GPU_DIRECT_MODE_LATENCY_BOUND  = 1u << 2,
    BINE_GPU_DIRECT_MODE_LATENCY_TRACE  = 1u << 3
} BineGpuDirectModeFlags;

typedef enum BineGpuDirectBatchFlags {
    BINE_GPU_DIRECT_BATCH_NONE             = 0u,
    BINE_GPU_DIRECT_BATCH_IS_FRAME_END     = 1u << 0,
    BINE_GPU_DIRECT_BATCH_URGENT_FLUSH     = 1u << 1,
    BINE_GPU_DIRECT_BATCH_NEEDS_COPY_WAIT  = 1u << 2,
    BINE_GPU_DIRECT_BATCH_SUBMIT_ABORTED   = 1u << 3,
    BINE_GPU_DIRECT_BATCH_NEEDS_POOL_RESET = 1u << 4
} BineGpuDirectBatchFlags;

typedef enum BineGpuSecondaryAbortReason {
    BINE_GPU_SEC_ABORT_PASS_BEGIN  = 0,
    BINE_GPU_SEC_ABORT_PASS_END    = 1,
    BINE_GPU_SEC_ABORT_SEGMENT_CUT = 2,
    BINE_GPU_SEC_ABORT_SYNC        = 3,
    BINE_GPU_SEC_ABORT_DIRECT      = 4,
    BINE_GPU_SEC_ABORT_SUBMISSION  = 5,
    BINE_GPU_SEC_ABORT_PENDING_OPS = 6,
    BINE_GPU_SEC_ABORT_ORDERED     = 7,
    BINE_GPU_SEC_ABORT_TRANSFER    = 8,
    BINE_GPU_SEC_ABORT_QUERY       = 9,
    BINE_GPU_SEC_ABORT_NON_READY   = 10,
    BINE_GPU_SEC_ABORT_COUNT       = 11
} BineGpuSecondaryAbortReason;

typedef enum BineGpuSecondaryPassFlags {
    BINE_GPU_SEC_PASS_NONE                = 0u,
    BINE_GPU_SEC_PASS_MIXED_DEPTH_SAMPLES = 1u << 0,
    BINE_GPU_SEC_PASS_MIXED_PASSES        = 1u << 1
} BineGpuSecondaryPassFlags;

typedef enum BineGpuCrumbKind {
    BINE_GPU_CRUMB_PASS              = 0,
    BINE_GPU_CRUMB_DRAW              = 1,
    BINE_GPU_CRUMB_DRAW_INDEXED      = 2,
    BINE_GPU_CRUMB_DRAW_INDIRECT     = 3,
    BINE_GPU_CRUMB_DISPATCH          = 4,
    BINE_GPU_CRUMB_DISPATCH_INDIRECT = 5,
    BINE_GPU_CRUMB_INTERNAL          = 6
} BineGpuCrumbKind;

typedef enum BineGpuBindlessImageKind {
    BINE_GPU_BINDLESS_IMG_PLAIN_2D       = 0,
    BINE_GPU_BINDLESS_IMG_ARRAY_2D       = 1,
    BINE_GPU_BINDLESS_IMG_DEPTH_2D       = 2,
    BINE_GPU_BINDLESS_IMG_DEPTH_2D_ARRAY = 3,
    BINE_GPU_BINDLESS_IMG_UINT_2D        = 4,
    BINE_GPU_BINDLESS_IMG_UINT_2D_ARRAY  = 5,
    BINE_GPU_BINDLESS_IMG_SINT_2D        = 6,
    BINE_GPU_BINDLESS_IMG_SINT_2D_ARRAY  = 7,
    BINE_GPU_BINDLESS_IMG_FLOAT_1D       = 8,
    BINE_GPU_BINDLESS_IMG_FLOAT_1D_ARRAY = 9,
    BINE_GPU_BINDLESS_IMG_UINT_1D        = 10,
    BINE_GPU_BINDLESS_IMG_UINT_1D_ARRAY  = 11,
    BINE_GPU_BINDLESS_IMG_SINT_1D        = 12,
    BINE_GPU_BINDLESS_IMG_SINT_1D_ARRAY  = 13,
    BINE_GPU_BINDLESS_IMG_FLOAT_3D       = 14,
    BINE_GPU_BINDLESS_IMG_UINT_3D        = 15,
    BINE_GPU_BINDLESS_IMG_SINT_3D        = 16
} BineGpuBindlessImageKind;

typedef enum BineGpuBindlessStatKind {
    BINE_GPU_BINDLESS_STAT_POOL_FULL         = 0,
    BINE_GPU_BINDLESS_STAT_RELAYOUT          = 1,
    BINE_GPU_BINDLESS_STAT_STALE_RETIRE_IMG  = 2,
    BINE_GPU_BINDLESS_STAT_STALE_RETIRE_SMP  = 3,
    BINE_GPU_BINDLESS_STAT_STALE_RETIRE_LIVE = 4
} BineGpuBindlessStatKind;

typedef enum BineGpuGplStatKind {
    BINE_GPU_GPL_STAT_LIB_HIT         = 0,
    BINE_GPU_GPL_STAT_LIB_MISS        = 1,
    BINE_GPU_GPL_STAT_PRE_RASTER_HIT  = 2,
    BINE_GPU_GPL_STAT_PRE_RASTER_MISS = 3,
    BINE_GPU_GPL_STAT_FS_HIT          = 4,
    BINE_GPU_GPL_STAT_FS_MISS         = 5,
    BINE_GPU_GPL_STAT_FAST_LINK       = 6,
    BINE_GPU_GPL_STAT_FAST_LINK_NS    = 7,
    BINE_GPU_GPL_STAT_OPT_LINK        = 8,
    BINE_GPU_GPL_STAT_OPT_LINK_NS     = 9,
    BINE_GPU_GPL_STAT_OPT_HIT         = 10
} BineGpuGplStatKind;

typedef enum BineGpuRenderingDescFlags {
    BINE_GPU_RENDERING_NONE                   = 0u,
    BINE_GPU_RENDERING_CONTENTS_SECONDARY     = 1u << 0,
    BINE_GPU_RENDERING_CONTENTS_INLINE        = 1u << 1,
    BINE_GPU_RENDERING_EMIT_PRE_HOST_BARRIER  = 1u << 2
} BineGpuRenderingDescFlags;

/* --- 1. SubmitCoalescer & PendingGpuLabelTable ------------------------------------------------ */

typedef struct BineGpuSubmitCoalescerConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t enabled;
    uint32_t eop_latency_flush;
    uint32_t max_units;
    uint32_t idle_min_units;
    uint32_t small_submit_units;
    uint32_t reserved0;
    uint64_t max_coalesce_us;
} BineGpuSubmitCoalescerConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuSubmitCoalescerConfig) == 40u,
                   "BineGpuSubmitCoalescerConfig must be 40 bytes");

static inline void bine_gpu_submit_coalescer_config_init(BineGpuSubmitCoalescerConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    cfg->enabled = 1u;
    cfg->eop_latency_flush = 0u;
    cfg->max_units = 768u;
    cfg->idle_min_units = 192u;
    cfg->small_submit_units = 32u;
    cfg->max_coalesce_us = 6000ull;
}

typedef struct BineGpuBoundaryInputs {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t current_tick;
    uint64_t now_ns;
    uint32_t recorded_units;
    uint32_t unsubmitted_gpu_labels;
    uint32_t more_queued_submits;
    uint32_t flags; /* BineGpuBoundaryInputFlags */
    BINE_PTR_FIELD(BineGpuRenderBoolQueryFn, is_gpu_idle_fn);
    BINE_PTR_FIELD(BineGpuRenderBoolQueryFn, is_gpu_draining_fn);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuBoundaryInputs;

BINE_STATIC_ASSERT(sizeof(BineGpuBoundaryInputs) == 64u,
                   "BineGpuBoundaryInputs must be 64 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuBoundaryInputs, is_gpu_idle_fn) == 40u,
                   "BineGpuBoundaryInputs::is_gpu_idle_fn offset mismatch");

static inline void bine_gpu_boundary_inputs_init(BineGpuBoundaryInputs *in) {
    if (in == NULL) {
        return;
    }
    bine_base_zero(in, sizeof(*in));
    in->struct_size = (uint32_t)sizeof(*in);
    in->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuFlushDecision {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t action; /* BineGpuFlushAction */
    uint32_t reason; /* BineGpuFlushReason */
    uint64_t next_wakeup_ns;
} BineGpuFlushDecision;

BINE_STATIC_ASSERT(sizeof(BineGpuFlushDecision) == 24u,
                   "BineGpuFlushDecision must be 24 bytes");

static inline void bine_gpu_flush_decision_init(BineGpuFlushDecision *out) {
    if (out == NULL) {
        return;
    }
    bine_base_zero(out, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

/* --- 2. SubmitSync & LowLatency --------------------------------------------------------------- */

typedef struct BineGpuSubmitSyncConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t log_enabled;
    uint32_t check_enabled;
} BineGpuSubmitSyncConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuSubmitSyncConfig) == 16u,
                   "BineGpuSubmitSyncConfig must be 16 bytes");

static inline void bine_gpu_submit_sync_config_init(BineGpuSubmitSyncConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuSemaphoreValue {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkSemaphore semaphore;
    uint64_t value;
    uint64_t stage_mask;
} BineGpuSemaphoreValue;

BINE_STATIC_ASSERT(sizeof(BineGpuSemaphoreValue) == 32u,
                   "BineGpuSemaphoreValue must be 32 bytes");

static inline void bine_gpu_semaphore_value_init(BineGpuSemaphoreValue *sv) {
    if (sv == NULL) {
        return;
    }
    bine_base_zero(sv, sizeof(*sv));
    sv->struct_size = (uint32_t)sizeof(*sv);
    sv->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuLowLatencyStatus {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t available;
    uint32_t backend; /* BineGpuLowLatencyBackend */
    uint64_t render_present_id;
} BineGpuLowLatencyStatus;

BINE_STATIC_ASSERT(sizeof(BineGpuLowLatencyStatus) == 24u,
                   "BineGpuLowLatencyStatus must be 24 bytes");

static inline void bine_gpu_low_latency_status_init(BineGpuLowLatencyStatus *st) {
    if (st == NULL) {
        return;
    }
    bine_base_zero(st, sizeof(*st));
    st->struct_size = (uint32_t)sizeof(*st);
    st->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

/* --- 3. SubmitLatencyTrace & DirectSubmitPool ------------------------------------------------- */

typedef struct BineGpuLatencyPercentiles {
    uint32_t sample_count;
    uint32_t p50_us;
    uint32_t p95_us;
    uint32_t p99_us;
    uint32_t max_us;
} BineGpuLatencyPercentiles;

BINE_STATIC_ASSERT(sizeof(BineGpuLatencyPercentiles) == 20u,
                   "BineGpuLatencyPercentiles must be 20 bytes");

typedef struct BineGpuLatencySnapshot {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuLatencyPercentiles metrics[BINE_GPU_LATENCY_METRIC_COUNT];
} BineGpuLatencySnapshot;

BINE_STATIC_ASSERT(sizeof(BineGpuLatencySnapshot) == 208u,
                   "BineGpuLatencySnapshot must be 208 bytes");

static inline void bine_gpu_latency_snapshot_init(BineGpuLatencySnapshot *snap) {
    if (snap == NULL) {
        return;
    }
    bine_base_zero(snap, sizeof(*snap));
    snap->struct_size = (uint32_t)sizeof(*snap);
    snap->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuDirectBatchMeta {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t timeline_tick;
    uint64_t batch_seq;
    uint64_t enqueue_ts_ns;
    uint32_t flags; /* BineGpuDirectBatchFlags */
    uint32_t pool_index;
} BineGpuDirectBatchMeta;

BINE_STATIC_ASSERT(sizeof(BineGpuDirectBatchMeta) == 40u,
                   "BineGpuDirectBatchMeta must be 40 bytes");

static inline void bine_gpu_direct_batch_meta_init(BineGpuDirectBatchMeta *meta) {
    if (meta == NULL) {
        return;
    }
    bine_base_zero(meta, sizeof(*meta));
    meta->struct_size = (uint32_t)sizeof(*meta);
    meta->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef void (*BineGpuDirectResetPoolFn)(void *user_data, uint32_t batch_index);
/* Invoked on `bb:VkSubmit` for a single batch (`*inout_aborted` set non-zero if aborted). */
typedef void (*BineGpuDirectSubmitSingleFn)(void *user_data, uint32_t batch_index,
                                            uint64_t enqueue_ts_ns, uint32_t *inout_aborted);
/* Invoked on `bb:VkSubmit` for a coalesced burst (`*out_aborted_mask` bit `i` set if `indices[i]` aborted). */
typedef void (*BineGpuDirectSubmitMultiFn)(void *user_data, const uint32_t *batch_indices,
                                           const uint64_t *enqueue_ts_ns, uint32_t count,
                                           uint32_t *out_aborted_mask);
typedef void (*BineGpuDirectRetireBatchFn)(void *user_data, uint32_t batch_index);
typedef uint64_t (*BineGpuDirectQueryTickFn)(void *user_data);
typedef void (*BineGpuDirectWaitTickFn)(void *user_data, uint64_t target_tick);
typedef void (*BineGpuDirectWorkerStartFn)(void *user_data);
/* Optional live mode query returning `BineGpuDirectModeFlags` (if NULL, uses global core modes). */
typedef uint32_t (*BineGpuDirectQueryModesFn)(void *user_data);

typedef struct BineGpuDirectSubmitHooks {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuDirectResetPoolFn, reset_pool_fn);
    BINE_PTR_FIELD(BineGpuDirectSubmitSingleFn, submit_batch_fn);
    BINE_PTR_FIELD(BineGpuDirectSubmitMultiFn, submit_batches_fn);
    BINE_PTR_FIELD(BineGpuDirectRetireBatchFn, retire_batch_fn);
    BINE_PTR_FIELD(BineGpuDirectQueryTickFn, query_completed_tick_fn);
    BINE_PTR_FIELD(BineGpuDirectWaitTickFn, wait_for_tick_fn);
    BINE_PTR_FIELD(BineGpuRenderBoolQueryFn, has_urgent_waiter_fn);
    BINE_PTR_FIELD(BineGpuDirectWorkerStartFn, on_worker_start_fn);
    BINE_PTR_FIELD(BineGpuDirectQueryModesFn, query_modes_fn);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuDirectSubmitHooks;

BINE_STATIC_ASSERT(sizeof(BineGpuDirectSubmitHooks) == 88u,
                   "BineGpuDirectSubmitHooks must be 88 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuDirectSubmitHooks, user_data) == 80u,
                   "BineGpuDirectSubmitHooks::user_data offset mismatch");

static inline void bine_gpu_direct_submit_hooks_init(BineGpuDirectSubmitHooks *hooks) {
    if (hooks == NULL) {
        return;
    }
    bine_base_zero(hooks, sizeof(*hooks));
    hooks->struct_size = (uint32_t)sizeof(*hooks);
    hooks->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuDirectSubmitStats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t queued_submits;
    uint32_t free_batches;
    uint64_t pending_batches;
    uint64_t submitted_batches;
    uint64_t submitted_multi_calls;
    uint64_t retired_batches;
    uint64_t last_retired_tick;
    uint64_t consumer_wakeups;
    uint64_t consumer_poll_wakeups;
    uint64_t harvest_calls;
} BineGpuDirectSubmitStats;

BINE_STATIC_ASSERT(sizeof(BineGpuDirectSubmitStats) == 80u,
                   "BineGpuDirectSubmitStats must be 80 bytes");

static inline void bine_gpu_direct_submit_stats_init(BineGpuDirectSubmitStats *st) {
    if (st == NULL) {
        return;
    }
    bine_base_zero(st, sizeof(*st));
    st->struct_size = (uint32_t)sizeof(*st);
    st->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

/* --- 4. GameSecondaries ----------------------------------------------------------------------- */

typedef struct BineGpuSecondaryPassFormats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t num_color_attachments;
    uint32_t rasterization_samples;
    uint32_t color_formats[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    uint32_t color_samples[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    uint32_t depth_format;
    uint32_t stencil_format;
    uint32_t depth_samples;
    uint32_t flags; /* BineGpuSecondaryPassFlags */
} BineGpuSecondaryPassFormats;

BINE_STATIC_ASSERT(sizeof(BineGpuSecondaryPassFormats) == 96u,
                   "BineGpuSecondaryPassFormats must be 96 bytes");

static inline void bine_gpu_secondary_pass_formats_init(BineGpuSecondaryPassFormats *fmt) {
    if (fmt == NULL) {
        return;
    }
    bine_base_zero(fmt, sizeof(*fmt));
    fmt->struct_size = (uint32_t)sizeof(*fmt);
    fmt->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    fmt->rasterization_samples = 1u;
    fmt->depth_samples = 1u;
}

typedef struct BineGpuGameSecondariesCounters {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t passes;
    uint64_t draws;
    uint64_t refused;
    uint64_t aborted;
} BineGpuGameSecondariesCounters;

BINE_STATIC_ASSERT(sizeof(BineGpuGameSecondariesCounters) == 40u,
                   "BineGpuGameSecondariesCounters must be 40 bytes");

static inline void bine_gpu_game_secondaries_counters_init(BineGpuGameSecondariesCounters *c) {
    if (c == NULL) {
        return;
    }
    bine_base_zero(c, sizeof(*c));
    c->struct_size = (uint32_t)sizeof(*c);
    c->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

/* --- 5. Breadcrumbs (`VK_AMD_buffer_marker` + `VK_EXT_device_fault`) -------------------------- */

typedef struct BINE_ALIGNAS(64) BineGpuBreadcrumbsSharedState {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t enabled;
    uint32_t draw_crumbs_enabled;
    uint32_t internal_crumbs_enabled;
    uint32_t reserved[11];
} BineGpuBreadcrumbsSharedState;

BINE_STATIC_ASSERT(sizeof(BineGpuBreadcrumbsSharedState) == 64u,
                   "BineGpuBreadcrumbsSharedState must be 64 bytes");

typedef struct BineGpuBreadcrumbsViewLookup {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t image_uid;
    uint64_t address;
    uint32_t created_pass;
    uint32_t freed_age;
    uint8_t known;
    uint8_t freed;
    uint8_t reserved[6];
} BineGpuBreadcrumbsViewLookup;

BINE_STATIC_ASSERT(sizeof(BineGpuBreadcrumbsViewLookup) == 40u,
                   "BineGpuBreadcrumbsViewLookup must be 40 bytes");

static inline void bine_gpu_breadcrumbs_view_lookup_init(BineGpuBreadcrumbsViewLookup *lk) {
    if (lk == NULL) {
        return;
    }
    bine_base_zero(lk, sizeof(*lk));
    lk->struct_size = (uint32_t)sizeof(*lk);
    lk->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef int32_t (*BineGpuBreadcrumbsVmaInfoFn)(void *user_data, uint64_t address,
                                               int32_t *out_prot, int32_t *out_type,
                                               uint64_t *out_end);
typedef int32_t (*BineGpuBreadcrumbsLookupViewFn)(void *user_data, uint64_t view_handle,
                                                  BineGpuBreadcrumbsViewLookup *out_lookup);

typedef struct BineGpuBreadcrumbsConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t enabled;
    uint32_t draw_crumbs_enabled;
    uint32_t internal_crumbs_enabled;
    uint32_t reserved0;
    BINE_PTR_FIELD(BineGpuBreadcrumbsVmaInfoFn, vma_info_fn);
    BINE_PTR_FIELD(BineGpuBreadcrumbsLookupViewFn, lookup_view_fn);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuBreadcrumbsConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuBreadcrumbsConfig) == 48u,
                   "BineGpuBreadcrumbsConfig must be 48 bytes");

static inline void bine_gpu_breadcrumbs_config_init(BineGpuBreadcrumbsConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    cfg->enabled = 1u;
}

typedef struct BineGpuPassAttachmentTrace {
    uint64_t view;
    uint64_t address;
    uint64_t image_uid;
    uint64_t htile;
    uint64_t cmask;
    uint64_t fmask;
    uint32_t guest_size;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t usage;
    uint32_t layout;
    uint32_t created_pass;
    uint32_t freed_pass;
    uint16_t samples;
    uint8_t load;
    uint8_t store;
    uint8_t stencil_load;
    uint8_t known;
    uint8_t freed;
    uint8_t reused;
    uint32_t reserved0;
} BineGpuPassAttachmentTrace;

BINE_STATIC_ASSERT(sizeof(BineGpuPassAttachmentTrace) == 96u,
                   "BineGpuPassAttachmentTrace must be 96 bytes");

typedef struct BineGpuPassTrace {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuPassAttachmentTrace colors[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    BineGpuPassAttachmentTrace depth;
    uint16_t width;
    uint16_t height;
    uint16_t layers;
    uint16_t reserved0;
    uint32_t pass_tick;
    uint8_t num_colors;
    uint8_t resumed;
    uint8_t mixed;
    uint8_t secondary_contents;
} BineGpuPassTrace;

BINE_STATIC_ASSERT(sizeof(BineGpuPassTrace) == 888u,
                   "BineGpuPassTrace must be 888 bytes");

static inline void bine_gpu_pass_trace_init(BineGpuPassTrace *pt) {
    uint32_t i;
    if (pt == NULL) {
        return;
    }
    bine_base_zero(pt, sizeof(*pt));
    pt->struct_size = (uint32_t)sizeof(*pt);
    pt->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    for (i = 0u; i < BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS; ++i) {
        pt->colors[i].samples = 1u;
    }
    pt->depth.samples = 1u;
}

typedef struct BineGpuCrumb {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t kind; /* BineGpuCrumbKind */
    uint32_t args_slot;
    uint32_t pass_info;
    uint32_t count[3];
    BINE_PTR_FIELD(const char *, name);
    uint64_t hash[2];
    uint64_t program[2];
    uint64_t address;
    uint64_t bytes;
    uint64_t reads[BINE_GPU_CRUMB_MAX_READS];
    uint32_t read_sizes[BINE_GPU_CRUMB_MAX_READS];
    char read_kinds[BINE_GPU_CRUMB_MAX_READS];
} BineGpuCrumb;

BINE_STATIC_ASSERT(sizeof(BineGpuCrumb) == 192u,
                   "BineGpuCrumb must be 192 bytes");

static inline void bine_gpu_crumb_init(BineGpuCrumb *c) {
    if (c == NULL) {
        return;
    }
    bine_base_zero(c, sizeof(*c));
    c->struct_size = (uint32_t)sizeof(*c);
    c->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    c->args_slot = 0xFFFFFFFFu;
    c->pass_info = 0xFFFFFFFFu;
}

/* --- 6. Bindless Descriptor Engine ------------------------------------------------------------ */

typedef struct BINE_ALIGNAS(64) BineGpuBindlessSharedState {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t available;
    uint32_t ready_tick_wanted;
    BineGpuVkDescriptorSetLayout layout;
    BineGpuVkDescriptorSet set;
    uint64_t release_epoch;
    uint64_t table_reset_epoch;
    uint64_t tick;
    uint64_t gpu_tick;
} BineGpuBindlessSharedState;

BINE_STATIC_ASSERT(sizeof(BineGpuBindlessSharedState) == 64u,
                   "BineGpuBindlessSharedState must be 64 bytes");

typedef struct BineGpuBindlessConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t requested;
    uint32_t ready_tick_wanted;
    uint32_t tick_check_wanted;
    uint32_t shader_stage_flags; /* VkShaderStageFlags */
    uint32_t image_capacities[BINE_GPU_BINDLESS_IMAGE_KIND_COUNT]; /* 0 = default ABI v2 sizes */
    uint32_t sampler_capacity;                                     /* 0 = default 1024 */
    BINE_PTR_FIELD(BineGpuRenderVoidTaskFn, on_memo_epoch_bump_fn);
    BINE_PTR_FIELD(BineGpuRenderStatBumpFn, on_stat_fn);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuBindlessConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuBindlessConfig) == 120u,
                   "BineGpuBindlessConfig must be 120 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuBindlessConfig, on_memo_epoch_bump_fn) == 96u,
                   "BineGpuBindlessConfig::on_memo_epoch_bump_fn offset mismatch");

static inline void bine_gpu_bindless_config_init(BineGpuBindlessConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    cfg->requested = 1u;
    cfg->ready_tick_wanted = 1u;
}

/* --- 7. GPL (`VK_EXT_graphics_pipeline_library`) & Disk Caches -------------------------------- */

typedef void (*BineGpuPipelineCacheLockFn)(void *user_data, int32_t exclusive);
typedef void (*BineGpuPipelineCacheUnlockFn)(void *user_data, int32_t exclusive);

#ifndef BINE_VK_FEAT_DYNAMIC_POLYGON_MODE
#define BINE_VK_FEAT_DYNAMIC_POLYGON_MODE (1ull << 46)
#endif
#ifndef BINE_VK_FEAT_DYNAMIC_PROVOKING_VERTEX
#define BINE_VK_FEAT_DYNAMIC_PROVOKING_VERTEX (1ull << 47)
#endif

typedef enum BineGpuGplConfigFlags {
    BINE_GPU_GPL_CONFIG_NONE = 0u,
    BINE_GPU_GPL_CONFIG_STATICS_EXT = (1u << 0),
    BINE_GPU_GPL_CONFIG_EDS3_PRE_RASTER = (1u << 1),
    BINE_GPU_GPL_CONFIG_FS_DYNAMIC_SPEC = (1u << 2)
} BineGpuGplConfigFlags;

typedef enum BineGpuGplCacheHeaderFlags {
    BINE_GPU_GPL_CACHE_FLAG_NONE = 0u,
    BINE_GPU_GPL_CACHE_FLAG_DYNAMIC_TOPOLOGY = (1u << 0),
    BINE_GPU_GPL_CACHE_FLAG_EDS3_PRE_RASTER = (1u << 1),
    BINE_GPU_GPL_CACHE_FLAG_FS_DYNAMIC_SPEC = (1u << 2)
} BineGpuGplCacheHeaderFlags;

#define BINE_GPU_GPL_CANONICAL_POLYGON_MODE 0u
#define BINE_GPU_GPL_CANONICAL_PROVOKING_VERTEX 0u
#define BINE_GPU_GPL_CANONICAL_NEG_ONE_TO_ONE 0u
#define BINE_GPU_GPL_CANONICAL_DEPTH_CLIP_ENABLE 1u
#define BINE_GPU_GPL_CANONICAL_DEPTH_CLAMP_ENABLE 0u

typedef struct BineGpuGplConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t retain_lto;
    uint32_t statics_ext_enabled; /* BineGpuGplConfigFlags */
    BINE_PTR_FIELD(BineGpuPipelineCacheLockFn, lock_pipeline_cache_fn);
    BINE_PTR_FIELD(BineGpuPipelineCacheUnlockFn, unlock_pipeline_cache_fn);
    BINE_PTR_FIELD(BineGpuRenderStatBumpFn, on_stat_fn);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuGplConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuGplConfig) == 48u,
                   "BineGpuGplConfig must be 48 bytes");

static inline void bine_gpu_gpl_config_init(BineGpuGplConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    cfg->retain_lto = 1u;
}

static inline void bine_gpu_gpl_config_set_eds3_pre_raster(BineGpuGplConfig *cfg, int32_t on) {
    if (cfg == NULL) {
        return;
    }
    if (on != 0) {
        cfg->statics_ext_enabled |= (uint32_t)BINE_GPU_GPL_CONFIG_EDS3_PRE_RASTER;
    } else {
        cfg->statics_ext_enabled &= ~(uint32_t)BINE_GPU_GPL_CONFIG_EDS3_PRE_RASTER;
    }
}

static inline int32_t bine_gpu_gpl_config_eds3_pre_raster_enabled(const BineGpuGplConfig *cfg) {
    return (cfg != NULL &&
            (cfg->statics_ext_enabled & (uint32_t)BINE_GPU_GPL_CONFIG_EDS3_PRE_RASTER) != 0u)
               ? 1
               : 0;
}

typedef struct BineGpuGplCacheKey {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t v2_module_version;
    uint32_t header_flags; /* BineGpuGplCacheHeaderFlags */
    uint64_t translator_hash;
    uint64_t ready_flags;
    uint64_t game_scan_fingerprint;
} BineGpuGplCacheKey;

BINE_STATIC_ASSERT(sizeof(BineGpuGplCacheKey) == 40u,
                   "BineGpuGplCacheKey must be 40 bytes");

static inline void bine_gpu_gpl_cache_key_init(BineGpuGplCacheKey *k) {
    if (k == NULL) {
        return;
    }
    bine_base_zero(k, sizeof(*k));
    k->struct_size = (uint32_t)sizeof(*k);
    k->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuGplVertexInputKey {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t topology;
    uint8_t primitive_restart_enable;
    uint8_t vertex_input_dynamic_state;
    uint8_t dynamic_topology;
    uint8_t reserved0;
} BineGpuGplVertexInputKey;

BINE_STATIC_ASSERT(sizeof(BineGpuGplVertexInputKey) == 16u,
                   "BineGpuGplVertexInputKey must be 16 bytes");

static inline void bine_gpu_gpl_vertex_input_key_init(BineGpuGplVertexInputKey *k) {
    if (k == NULL) {
        return;
    }
    bine_base_zero(k, sizeof(*k));
    k->struct_size = (uint32_t)sizeof(*k);
    k->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    k->topology = 3u; /* VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST */
    k->vertex_input_dynamic_state = 1u;
}

typedef struct BineGpuGplPreRasterKey {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vs_hash;
    uint64_t gs_hash;
    uint64_t tcs_hash;
    uint64_t tes_hash;
    BineGpuVkPipelineLayout layout;
    uint32_t polygon_mode;
    uint32_t provoking_vertex;
    uint32_t patch_control_points;
    uint8_t negative_one_to_one;
    uint8_t depth_clip_enable;
    uint8_t depth_clamp_enable;
    uint8_t reserved0;
} BineGpuGplPreRasterKey;

BINE_STATIC_ASSERT(sizeof(BineGpuGplPreRasterKey) == 64u,
                   "BineGpuGplPreRasterKey must be 64 bytes");

static inline void bine_gpu_gpl_pre_raster_key_init(BineGpuGplPreRasterKey *k) {
    if (k == NULL) {
        return;
    }
    bine_base_zero(k, sizeof(*k));
    k->struct_size = (uint32_t)sizeof(*k);
    k->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    k->depth_clip_enable = BINE_GPU_GPL_CANONICAL_DEPTH_CLIP_ENABLE;
}

static inline void bine_gpu_gpl_pre_raster_key_normalize_eds3(BineGpuGplPreRasterKey *k) {
    if (k == NULL) {
        return;
    }
    k->polygon_mode = BINE_GPU_GPL_CANONICAL_POLYGON_MODE;
    k->provoking_vertex = BINE_GPU_GPL_CANONICAL_PROVOKING_VERTEX;
    k->negative_one_to_one = (uint8_t)BINE_GPU_GPL_CANONICAL_NEG_ONE_TO_ONE;
    k->depth_clip_enable = (uint8_t)BINE_GPU_GPL_CANONICAL_DEPTH_CLIP_ENABLE;
    k->depth_clamp_enable = (uint8_t)BINE_GPU_GPL_CANONICAL_DEPTH_CLAMP_ENABLE;
}

typedef struct BineGpuGplPreRasterDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkShaderModule vs_module;
    BineGpuVkShaderModule gs_module;
    BineGpuVkShaderModule tcs_module;
    BineGpuVkShaderModule tes_module;
    uint32_t vs_subgroup_size;  /* 0 = unspecified */
    uint32_t gs_subgroup_size;  /* 0 = unspecified */
    uint32_t tcs_subgroup_size; /* 0 = unspecified */
    uint32_t tes_subgroup_size; /* 0 = unspecified */
} BineGpuGplPreRasterDesc;

BINE_STATIC_ASSERT(sizeof(BineGpuGplPreRasterDesc) == 56u,
                   "BineGpuGplPreRasterDesc must be 56 bytes");

static inline void bine_gpu_gpl_pre_raster_desc_init(BineGpuGplPreRasterDesc *d) {
    if (d == NULL) {
        return;
    }
    bine_base_zero(d, sizeof(*d));
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuGplFragmentShaderKey {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t fs_hash;
    uint64_t color_spec_hash;
    BineGpuVkPipelineLayout layout;
    uint32_t rasterization_samples;
    uint8_t sample_shading_enable;
    uint8_t has_spec_constants;
    uint16_t reserved0;
} BineGpuGplFragmentShaderKey;

BINE_STATIC_ASSERT(sizeof(BineGpuGplFragmentShaderKey) == 40u,
                   "BineGpuGplFragmentShaderKey must be 40 bytes");

static inline void bine_gpu_gpl_fragment_shader_key_init(BineGpuGplFragmentShaderKey *k) {
    if (k == NULL) {
        return;
    }
    bine_base_zero(k, sizeof(*k));
    k->struct_size = (uint32_t)sizeof(*k);
    k->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    k->rasterization_samples = 1u;
}

static inline void bine_gpu_gpl_fragment_shader_key_clear_spec(BineGpuGplFragmentShaderKey *k) {
    if (k == NULL) {
        return;
    }
    k->color_spec_hash = 0u;
    k->has_spec_constants = 0u;
}

typedef struct BineGpuGplFragmentShaderDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuVkShaderModule fs_module;
    uint32_t fs_subgroup_size; /* 0 = unspecified */
    uint32_t reserved0;
    uint32_t spec_values[BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS];
} BineGpuGplFragmentShaderDesc;

BINE_STATIC_ASSERT(sizeof(BineGpuGplFragmentShaderDesc) == 248u,
                   "BineGpuGplFragmentShaderDesc must be 248 bytes");

static inline void bine_gpu_gpl_fragment_shader_desc_init(BineGpuGplFragmentShaderDesc *d) {
    if (d == NULL) {
        return;
    }
    bine_base_zero(d, sizeof(*d));
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

typedef struct BineGpuGplBlendAttachment {
    uint32_t blend_enable;
    uint32_t src_color_blend_factor;
    uint32_t dst_color_blend_factor;
    uint32_t color_blend_op;
    uint32_t src_alpha_blend_factor;
    uint32_t dst_alpha_blend_factor;
    uint32_t alpha_blend_op;
    uint32_t color_write_mask;
} BineGpuGplBlendAttachment;

BINE_STATIC_ASSERT(sizeof(BineGpuGplBlendAttachment) == 32u,
                   "BineGpuGplBlendAttachment must be 32 bytes");

typedef struct BineGpuGplFragmentOutputKey {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t num_color_attachments;
    uint32_t color_formats[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    uint32_t depth_format;
    uint32_t stencil_format;
    uint32_t rasterization_samples;
    uint8_t sample_shading_enable;
    uint8_t reserved0[3];
    uint32_t reserved1;
    uint64_t blend_hash;
} BineGpuGplFragmentOutputKey;

BINE_STATIC_ASSERT(sizeof(BineGpuGplFragmentOutputKey) == 72u,
                   "BineGpuGplFragmentOutputKey must be 72 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuGplFragmentOutputKey, blend_hash) == 64u,
                   "BineGpuGplFragmentOutputKey::blend_hash offset mismatch");

static inline void bine_gpu_gpl_fragment_output_key_init(BineGpuGplFragmentOutputKey *k) {
    if (k == NULL) {
        return;
    }
    bine_base_zero(k, sizeof(*k));
    k->struct_size = (uint32_t)sizeof(*k);
    k->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    k->rasterization_samples = 1u;
}

typedef struct BineGpuGplFragmentOutputDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuGplBlendAttachment blend_attachments[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    uint32_t color_samples[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    uint32_t depth_samples;
    uint32_t logic_op;
    uint8_t logic_op_enable;
    uint8_t mixed_depth_samples;
    uint8_t reserved0[6];
} BineGpuGplFragmentOutputDesc;

BINE_STATIC_ASSERT(sizeof(BineGpuGplFragmentOutputDesc) == 312u,
                   "BineGpuGplFragmentOutputDesc must be 312 bytes");

static inline void bine_gpu_gpl_fragment_output_desc_init(BineGpuGplFragmentOutputDesc *d) {
    uint32_t i;
    if (d == NULL) {
        return;
    }
    bine_base_zero(d, sizeof(*d));
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    d->logic_op = 3u; /* VK_LOGIC_OP_COPY */
    d->depth_samples = 1u;
    for (i = 0u; i < BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS; ++i) {
        d->color_samples[i] = 1u;
    }
}

typedef struct BineGpuGplFullPipelineKey {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuGplVertexInputKey vi;
    BineGpuGplPreRasterKey pr;
    BineGpuGplFragmentShaderKey fs;
    BineGpuGplFragmentOutputKey fo;
} BineGpuGplFullPipelineKey;

BINE_STATIC_ASSERT(sizeof(BineGpuGplFullPipelineKey) == 200u,
                   "BineGpuGplFullPipelineKey must be 200 bytes");

static inline void bine_gpu_gpl_full_pipeline_key_init(BineGpuGplFullPipelineKey *k) {
    if (k == NULL) {
        return;
    }
    bine_base_zero(k, sizeof(*k));
    k->struct_size = (uint32_t)sizeof(*k);
    k->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    bine_gpu_gpl_vertex_input_key_init(&k->vi);
    bine_gpu_gpl_pre_raster_key_init(&k->pr);
    bine_gpu_gpl_fragment_shader_key_init(&k->fs);
    bine_gpu_gpl_fragment_output_key_init(&k->fo);
}

typedef struct BineGpuGplPipelineStateEntry {
    uint32_t struct_size;
    uint32_t abi_version;
    BineGpuGplVertexInputKey vi_key;
    BineGpuGplPreRasterKey pr_key;
    uint64_t vs_pgm_hash;
    uint64_t vs_stage_state_hash;
    uint32_t vs_subgroup_size;
    uint32_t fs_subgroup_size;
    BineGpuGplFragmentShaderKey fs_key;
    uint64_t fs_pgm_hash;
    uint64_t fs_stage_state_hash;
    uint32_t fs_spec_values[BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS];
    BineGpuGplFragmentOutputKey fo_key;
    BineGpuGplFragmentOutputDesc fo_desc;
} BineGpuGplPipelineStateEntry;

BINE_STATIC_ASSERT(sizeof(BineGpuGplPipelineStateEntry) == 776u,
                   "BineGpuGplPipelineStateEntry must be 776 bytes");

static inline void bine_gpu_gpl_pipeline_state_entry_init(BineGpuGplPipelineStateEntry *e) {
    if (e == NULL) {
        return;
    }
    bine_base_zero(e, sizeof(*e));
    e->struct_size = (uint32_t)sizeof(*e);
    e->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    bine_gpu_gpl_vertex_input_key_init(&e->vi_key);
    bine_gpu_gpl_pre_raster_key_init(&e->pr_key);
    bine_gpu_gpl_fragment_shader_key_init(&e->fs_key);
    bine_gpu_gpl_fragment_output_key_init(&e->fo_key);
    bine_gpu_gpl_fragment_output_desc_init(&e->fo_desc);
    e->vs_subgroup_size = 64u;
    e->fs_subgroup_size = 64u;
}

typedef struct BineGpuGplSpirvEntry {
    uint32_t struct_size;
    uint32_t abi_version;
    uint8_t stage; /* 0 = Fragment, 1 = Vertex, 2 = Compute */
    uint8_t sample_shading_enable;
    uint8_t has_spec_constants;
    uint8_t reserved0;
    uint32_t subgroup_size;
    uint64_t pgm_hash;
    uint64_t stage_state_hash;
    uint32_t spec_values[BINE_GPU_RENDER_GPL_MAX_SPEC_CONSTANTS];
    uint32_t spirv_word_count;
    uint32_t reserved1;
    BINE_PTR_FIELD(const uint32_t *, spirv_words);
} BineGpuGplSpirvEntry;

BINE_STATIC_ASSERT(sizeof(BineGpuGplSpirvEntry) == 272u,
                   "BineGpuGplSpirvEntry must be 272 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuGplSpirvEntry, spirv_words) == 264u,
                   "BineGpuGplSpirvEntry::spirv_words offset mismatch");

static inline void bine_gpu_gpl_spirv_entry_init(BineGpuGplSpirvEntry *e) {
    if (e == NULL) {
        return;
    }
    bine_base_zero(e, sizeof(*e));
    e->struct_size = (uint32_t)sizeof(*e);
    e->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    e->subgroup_size = 64u;
}

typedef void (*BineGpuGplPipelineEntryVisitFn)(void *user_data,
                                               const BineGpuGplPipelineStateEntry *entry);
typedef void (*BineGpuGplSpirvEntryVisitFn)(void *user_data, const BineGpuGplSpirvEntry *entry);
typedef void (*BineGpuBlobVisitFn)(void *user_data, const uint8_t *bytes, uint64_t size);

typedef struct BineGpuGplStats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t vertex_input_count;
    uint64_t pre_raster_count;
    uint64_t fragment_shader_count;
    uint64_t fragment_output_count;
    uint64_t hits;
    uint64_t misses;
    uint64_t pre_raster_hits;
    uint64_t pre_raster_misses;
    uint64_t fs_hits;
    uint64_t fs_misses;
    uint64_t fast_links;
    uint64_t optimized_links;
    uint64_t optimized_hits;
    uint64_t fast_link_total_ns;
    uint64_t optimized_link_total_ns;
} BineGpuGplStats;

BINE_STATIC_ASSERT(sizeof(BineGpuGplStats) == 128u,
                   "BineGpuGplStats must be 128 bytes");

static inline void bine_gpu_gpl_stats_init(BineGpuGplStats *st) {
    if (st == NULL) {
        return;
    }
    bine_base_zero(st, sizeof(*st));
    st->struct_size = (uint32_t)sizeof(*st);
    st->abi_version = BINE_GPU_RENDER_ABI_VERSION;
}

/* --- 8. Neutral SchedulerCore Mechanics ------------------------------------------------------- */

typedef struct BineGpuSchedulerCoreConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t renders_frames;
    uint32_t pending_poll_limit_enabled;
    uint32_t tick_wait_watchdog_enabled;
    uint32_t reserved0;
    BINE_PTR_FIELD(BineVkInstanceHandle, instance);
    BINE_PTR_FIELD(BineVkTimelineHandle, work_timeline);
} BineGpuSchedulerCoreConfig;

BINE_STATIC_ASSERT(sizeof(BineGpuSchedulerCoreConfig) == 40u,
                   "BineGpuSchedulerCoreConfig must be 40 bytes");

static inline void bine_gpu_scheduler_core_config_init(BineGpuSchedulerCoreConfig *cfg) {
    if (cfg == NULL) {
        return;
    }
    bine_base_zero(cfg, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    cfg->pending_poll_limit_enabled = 1u;
}

typedef struct BineGpuRenderingAttachment {
    BineGpuVkImageView image_view;
    uint32_t image_layout;
    uint32_t load_op;
    uint32_t store_op;
    uint32_t clear_value[4];
    uint32_t reserved0;
} BineGpuRenderingAttachment;

BINE_STATIC_ASSERT(sizeof(BineGpuRenderingAttachment) == 40u,
                   "BineGpuRenderingAttachment must be 40 bytes");

typedef struct BineGpuRenderingDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t width;
    uint32_t height;
    uint32_t layer_count;
    uint32_t num_color_attachments;
    uint32_t has_depth;
    uint32_t has_stencil;
    uint32_t flags; /* BineGpuRenderingDescFlags */
    uint32_t crumb_stream;
    uint32_t crumb_id;
    uint32_t reserved0;
    uint64_t pre_barrier_src_stage;
    uint64_t pre_barrier_src_access;
    uint64_t pre_barrier_dst_stage;
    uint64_t pre_barrier_dst_access;
    BineGpuRenderingAttachment colors[BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS];
    BineGpuRenderingAttachment depth;
    BineGpuRenderingAttachment stencil;
} BineGpuRenderingDesc;

BINE_STATIC_ASSERT(sizeof(BineGpuRenderingDesc) == 480u,
                   "BineGpuRenderingDesc must be 480 bytes");

static inline void bine_gpu_rendering_desc_init(BineGpuRenderingDesc *d) {
    if (d == NULL) {
        return;
    }
    bine_base_zero(d, sizeof(*d));
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    d->layer_count = 1u;
}

typedef struct BineGpuQueueSubmitDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t submit_kind; /* BineGpuSubmitKind */
    uint32_t num_waits;
    uint32_t num_signals;
    uint32_t num_cmdbufs;
    uint64_t present_id;
    BineGpuVkFence fence;
    BINE_PTR_FIELD(const BineGpuVkCommandBuffer *, cmdbufs);
    BINE_PTR_FIELD(BineGpuRenderVoidTaskFn, before_submit_fn);
    BINE_PTR_FIELD(void *, before_submit_user_data);
    BineGpuSemaphoreValue waits[BINE_GPU_MAX_SUBMIT_SEMAPHORES];
    BineGpuSemaphoreValue signals[BINE_GPU_MAX_SUBMIT_SEMAPHORES];
} BineGpuQueueSubmitDesc;

BINE_STATIC_ASSERT(sizeof(BineGpuQueueSubmitDesc) == 320u,
                   "BineGpuQueueSubmitDesc must be 320 bytes");
BINE_STATIC_ASSERT(offsetof(BineGpuQueueSubmitDesc, cmdbufs) == 40u,
                   "BineGpuQueueSubmitDesc::cmdbufs offset mismatch");

static inline void bine_gpu_queue_submit_desc_init(BineGpuQueueSubmitDesc *d) {
    uint32_t i;
    if (d == NULL) {
        return;
    }
    bine_base_zero(d, sizeof(*d));
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = BINE_GPU_RENDER_ABI_VERSION;
    for (i = 0u; i < BINE_GPU_MAX_SUBMIT_SEMAPHORES; ++i) {
        bine_gpu_semaphore_value_init(&d->waits[i]);
        bine_gpu_semaphore_value_init(&d->signals[i]);
    }
}

/* --- Root Function Table (`BineGpuRenderApi`) ------------------------------------------------- */

typedef void (*BineGpuRender_submit_mutex_set_watchdog_diag_fn)(int32_t enabled);
typedef int32_t (*BineGpuRender_submit_mutex_get_watchdog_diag_fn)(void);
typedef BineGpuSubmitMutexHandle (*BineGpuRender_submit_mutex_create_fn)(void);
typedef void (*BineGpuRender_submit_mutex_destroy_fn)(BineGpuSubmitMutexHandle h);
typedef BineGpuSubmitMutexHandle (*BineGpuRender_queue_mutex_get_fn)(void);
typedef BineGpuSubmitMutexHandle (*BineGpuRender_scheduler_submit_mutex_get_fn)(void);
typedef void (*BineGpuRender_submit_mutex_lock_fn)(BineGpuSubmitMutexHandle h, const char *where);
typedef void (*BineGpuRender_submit_mutex_unlock_fn)(BineGpuSubmitMutexHandle h);
typedef int32_t (*BineGpuRender_submit_mutex_try_lock_fn)(BineGpuSubmitMutexHandle h);
typedef uint32_t (*BineGpuRender_submit_mutex_describe_fn)(BineGpuSubmitMutexHandle h, char *out_buf, uint32_t out_cap);
typedef BineGpuSubmitOrderHandle (*BineGpuRender_submit_order_create_fn)(int32_t enabled);
typedef void (*BineGpuRender_submit_order_destroy_fn)(BineGpuSubmitOrderHandle h);
typedef int32_t (*BineGpuRender_submit_order_enabled_fn)(BineGpuSubmitOrderHandle h);
typedef void (*BineGpuRender_submit_order_lock_fn)(BineGpuSubmitOrderHandle h);
typedef void (*BineGpuRender_submit_order_unlock_fn)(BineGpuSubmitOrderHandle h);
typedef BineGpuLabelTableHandle (*BineGpuRender_label_table_create_fn)(void);
typedef void (*BineGpuRender_label_table_destroy_fn)(BineGpuLabelTableHandle h);
typedef void (*BineGpuRender_label_table_record_fn)(BineGpuLabelTableHandle h, uint64_t address, uint64_t value, uint64_t tick);
typedef int32_t (*BineGpuRender_label_table_lookup_latest_fn)(BineGpuLabelTableHandle h, uint64_t address, uint64_t completed_tick, uint64_t *out_value, uint64_t *out_tick);
typedef void (*BineGpuRender_label_table_clear_fn)(BineGpuLabelTableHandle h);
typedef BineGpuSubmitCoalescerHandle (*BineGpuRender_submit_coalescer_create_fn)(const BineGpuSubmitCoalescerConfig *cfg);
typedef void (*BineGpuRender_submit_coalescer_destroy_fn)(BineGpuSubmitCoalescerHandle h);
typedef int32_t (*BineGpuRender_submit_coalescer_get_config_fn)(BineGpuSubmitCoalescerHandle h, BineGpuSubmitCoalescerConfig *out_cfg);
typedef void (*BineGpuRender_submit_coalescer_record_gpu_label_fn)(BineGpuSubmitCoalescerHandle h, uint64_t address, uint64_t value, uint64_t tick, uint64_t now_ns);
typedef void (*BineGpuRender_submit_coalescer_mark_cpu_boundary_mask_fn)(BineGpuSubmitCoalescerHandle h, uint64_t tick, uint32_t mask);
typedef uint32_t (*BineGpuRender_submit_coalescer_get_cpu_boundary_flags_fn)(BineGpuSubmitCoalescerHandle h, uint64_t current_tick);
typedef int32_t (*BineGpuRender_submit_coalescer_lookup_latest_gpu_label_fn)(BineGpuSubmitCoalescerHandle h, uint64_t address, uint64_t completed_tick, int32_t use_internal_completed, uint64_t *out_value, uint64_t *out_tick);
typedef void (*BineGpuRender_submit_coalescer_on_tick_completed_fn)(BineGpuSubmitCoalescerHandle h, uint64_t completed_tick);
typedef uint64_t (*BineGpuRender_submit_coalescer_get_completed_tick_fn)(BineGpuSubmitCoalescerHandle h);
typedef int32_t (*BineGpuRender_submit_coalescer_has_unsubmitted_fn)(BineGpuSubmitCoalescerHandle h, uint64_t current_tick);
typedef uint32_t (*BineGpuRender_submit_coalescer_unsubmitted_gpu_label_count_fn)(BineGpuSubmitCoalescerHandle h, uint64_t current_tick);
typedef uint64_t (*BineGpuRender_submit_coalescer_unflushed_deadline_ns_fn)(BineGpuSubmitCoalescerHandle h, uint64_t current_tick);
typedef void (*BineGpuRender_submit_coalescer_on_flushed_fn)(BineGpuSubmitCoalescerHandle h, uint64_t next_tick, uint64_t now_ns);
typedef void (*BineGpuRender_submit_coalescer_note_flush_telemetry_fn)(BineGpuSubmitCoalescerHandle h, uint32_t recorded_units, int32_t eop_latency_triggered);
typedef void (*BineGpuRender_submit_coalescer_get_telemetry_fn)(BineGpuSubmitCoalescerHandle h, int32_t reset, uint64_t *out_eop_flushes, uint64_t *out_small_submits);
typedef void (*BineGpuRender_submit_coalescer_set_pending_cpu_signals_fn)(BineGpuSubmitCoalescerHandle h, uint32_t count);
typedef uint32_t (*BineGpuRender_submit_coalescer_get_pending_cpu_signals_fn)(BineGpuSubmitCoalescerHandle h);
typedef int32_t (*BineGpuRender_submit_coalescer_decide_boundary_fn)(BineGpuSubmitCoalescerHandle h, const BineGpuBoundaryInputs *in, BineGpuFlushDecision *out_decision);
typedef void (*BineGpuRender_submit_sync_configure_fn)(const BineGpuSubmitSyncConfig *cfg);
typedef int32_t (*BineGpuRender_submit_sync_enabled_fn)(void);
typedef int32_t (*BineGpuRender_submit_sync_check_enabled_fn)(void);
typedef void (*BineGpuRender_submit_sync_note_timeline_fn)(BineGpuVkSemaphore semaphore);
typedef void (*BineGpuRender_submit_sync_note_bind_signal_fn)(BineGpuVkSemaphore semaphore);
typedef void (*BineGpuRender_submit_sync_note_bind_wait_fn)(uint64_t wait_tick, uint64_t signal_tick);
typedef void (*BineGpuRender_submit_sync_record_fn)(BineGpuVkDevice device, BineGpuVkQueue queue, uint32_t submit_kind, const BineGpuSemaphoreValue *waits, uint32_t wait_count, const BineGpuSemaphoreValue *signals, uint32_t signal_count);
typedef void (*BineGpuRender_submit_sync_report_fn)(const char *reason);
typedef int32_t (*BineGpuRender_low_latency_init_fn)(BineVkInstanceHandle instance, int32_t initial_effective_mode, BineGpuLowLatencyStatus *out_status);
typedef int32_t (*BineGpuRender_low_latency_get_status_fn)(BineGpuLowLatencyStatus *out_status);
typedef void (*BineGpuRender_low_latency_swapchain_created_fn)(BineGpuVkSwapchainKHR swapchain);
typedef void (*BineGpuRender_low_latency_swapchain_destroying_fn)(BineGpuVkSwapchainKHR swapchain);
typedef void (*BineGpuRender_low_latency_apply_mode_fn)(int32_t effective_mode);
typedef void (*BineGpuRender_low_latency_set_generated_presents_fn)(int32_t enabled);
typedef void (*BineGpuRender_low_latency_game_frame_start_fn)(void);
typedef void (*BineGpuRender_low_latency_game_frame_end_fn)(void);
typedef uint64_t (*BineGpuRender_low_latency_render_present_id_fn)(void);
typedef void (*BineGpuRender_low_latency_render_submit_start_fn)(void);
typedef uint64_t (*BineGpuRender_low_latency_render_submit_end_fn)(void);
typedef void (*BineGpuRender_low_latency_present_start_fn)(uint64_t id, int32_t generated);
typedef void (*BineGpuRender_low_latency_present_end_fn)(uint64_t id, int32_t generated);
typedef void (*BineGpuRender_direct_submit_set_modes_fn)(uint32_t mode_flags);
typedef uint32_t (*BineGpuRender_direct_submit_get_modes_fn)(void);
typedef uint64_t (*BineGpuRender_latency_trace_now_ns_fn)(void);
typedef void (*BineGpuRender_latency_trace_record_us_fn)(uint32_t metric, uint32_t duration_us);
typedef void (*BineGpuRender_latency_trace_record_ns_fn)(uint32_t metric, uint64_t duration_ns);
typedef void (*BineGpuRender_latency_trace_note_submit_returned_ns_fn)(uint64_t submit_return_ns);
typedef void (*BineGpuRender_latency_trace_note_next_enqueue_ns_fn)(uint64_t ts_ns);
typedef int32_t (*BineGpuRender_latency_trace_take_snapshot_and_reset_fn)(BineGpuLatencySnapshot *out_snapshot);
typedef uint32_t (*BineGpuRender_latency_trace_format_summary_fn)(const BineGpuLatencySnapshot *snap, char *out_buf, uint32_t out_cap);
typedef void (*BineGpuRender_latency_trace_on_flip_maybe_print_fn)(uint64_t now_ns, int32_t trace_enabled);
typedef void (*BineGpuRender_latency_trace_reset_fn)(void);
typedef BineGpuDirectSubmitPoolHandle (*BineGpuRender_direct_submit_pool_create_fn)(void);
typedef void (*BineGpuRender_direct_submit_pool_destroy_fn)(BineGpuDirectSubmitPoolHandle h);
typedef int32_t (*BineGpuRender_direct_submit_pool_start_fn)(BineGpuDirectSubmitPoolHandle h, const BineGpuDirectSubmitHooks *hooks);
typedef int32_t (*BineGpuRender_direct_submit_pool_acquire_free_fn)(BineGpuDirectSubmitPoolHandle h, uint32_t *out_batch_index);
typedef int32_t (*BineGpuRender_direct_submit_pool_enqueue_fn)(BineGpuDirectSubmitPoolHandle h, const BineGpuDirectBatchMeta *meta);
typedef void (*BineGpuRender_direct_submit_pool_wake_fn)(BineGpuDirectSubmitPoolHandle h);
typedef void (*BineGpuRender_direct_submit_pool_drain_fn)(BineGpuDirectSubmitPoolHandle h);
typedef void (*BineGpuRender_direct_submit_pool_shutdown_fn)(BineGpuDirectSubmitPoolHandle h);
typedef int32_t (*BineGpuRender_direct_submit_pool_get_stats_fn)(BineGpuDirectSubmitPoolHandle h, BineGpuDirectSubmitStats *out_stats);
typedef void (*BineGpuRender_game_secondaries_set_enabled_fn)(int32_t enabled);
typedef int32_t (*BineGpuRender_game_secondaries_get_enabled_fn)(void);
typedef int32_t (*BineGpuRender_game_secondaries_active_fn)(void);
typedef int32_t (*BineGpuRender_game_secondaries_begin_fn)(const void *scheduler_token, BineVkInstanceHandle instance, BineVkTimelineHandle timeline, const BineGpuSecondaryPassFormats *formats, BineGpuVkCommandBuffer *out_secondary_cb);
typedef int32_t (*BineGpuRender_game_secondaries_commit_or_discard_fn)(const void *scheduler_token, int32_t primary_ok, uint32_t draw_count, BineGpuVkCommandBuffer *out_secondary_cb);
typedef void (*BineGpuRender_game_secondaries_abort_fn)(const void *scheduler_token);
typedef void (*BineGpuRender_game_secondaries_note_abort_fn)(uint32_t reason);
typedef void (*BineGpuRender_game_secondaries_note_refused_fn)(void);
typedef int32_t (*BineGpuRender_game_secondaries_snapshot_fn)(BineGpuGameSecondariesCounters *out_counters);
typedef void (*BineGpuRender_game_secondaries_report_fn)(void);
typedef void (*BineGpuRender_game_secondaries_release_scheduler_fn)(const void *scheduler_token);
typedef void (*BineGpuRender_breadcrumbs_configure_fn)(const BineGpuBreadcrumbsConfig *cfg);
typedef const BineGpuBreadcrumbsSharedState * (*BineGpuRender_breadcrumbs_shared_state_fn)(void);
typedef uint32_t (*BineGpuRender_breadcrumbs_new_stream_fn)(BineVkInstanceHandle instance, const char *name);
typedef uint32_t (*BineGpuRender_breadcrumbs_note_fn)(uint32_t stream, const BineGpuCrumb *crumb);
typedef uint32_t (*BineGpuRender_breadcrumbs_note_pass_fn)(const BineGpuPassTrace *pass_trace);
typedef void (*BineGpuRender_breadcrumbs_mark_fn)(BineGpuVkCommandBuffer cmdbuf, uint32_t stream, uint32_t id, int32_t after);
typedef uint32_t (*BineGpuRender_breadcrumbs_args_slot_fn)(void);
typedef void (*BineGpuRender_breadcrumbs_copy_args_fn)(BineGpuVkCommandBuffer cmdbuf, BineGpuVkBuffer args_buffer, uint64_t offset, uint32_t slot);
typedef void (*BineGpuRender_breadcrumbs_report_device_lost_fn)(const char *where);
typedef void (*BineGpuRender_breadcrumbs_report_stuck_fn)(const char *where);
typedef void (*BineGpuRender_breadcrumbs_report_unfinished_fn)(const char *where);
typedef void (*BineGpuRender_breadcrumbs_print_progress_fn)(void);
typedef int32_t (*BineGpuRender_bindless_init_fn)(BineVkInstanceHandle instance, const BineGpuBindlessConfig *cfg);
typedef void (*BineGpuRender_bindless_shutdown_fn)(void);
typedef const BineGpuBindlessSharedState * (*BineGpuRender_bindless_shared_state_fn)(void);
typedef uint32_t (*BineGpuRender_bindless_acquire_image_fn)(uint32_t kind, uint64_t view_id, BineGpuVkImageView view, uint32_t layout, int32_t *out_created);
typedef uint32_t (*BineGpuRender_bindless_acquire_external_image_fn)(uint32_t kind, BineGpuVkImageView view, uint32_t layout, int32_t *out_created);
typedef uint32_t (*BineGpuRender_bindless_acquire_sampler_fn)(uint64_t key, BineGpuVkSampler sampler);
typedef int32_t (*BineGpuRender_bindless_release_view_fn)(uint64_t view_id, int32_t v2_ready_cleared);
typedef int32_t (*BineGpuRender_bindless_release_external_view_fn)(BineGpuVkImageView view);
typedef int32_t (*BineGpuRender_bindless_release_sampler_fn)(BineGpuVkSampler sampler);
typedef void (*BineGpuRender_bindless_notify_tick_fn)(uint64_t tick);
typedef void (*BineGpuRender_bindless_notify_gpu_tick_fn)(uint64_t gpu_tick);
typedef void (*BineGpuRender_bindless_note_recording_tick_fn)(uint64_t recording_tick);
typedef BineGpuGplManagerHandle (*BineGpuRender_gpl_manager_create_fn)(BineVkInstanceHandle instance, const BineGpuGplConfig *cfg);
typedef void (*BineGpuRender_gpl_manager_destroy_fn)(BineGpuGplManagerHandle h);
typedef void (*BineGpuRender_gpl_manager_shutdown_fn)(BineGpuGplManagerHandle h);
typedef int32_t (*BineGpuRender_gpl_manager_is_supported_fn)(BineGpuGplManagerHandle h);
typedef int32_t (*BineGpuRender_gpl_manager_retains_lto_fn)(BineGpuGplManagerHandle h);
typedef uint64_t (*BineGpuRender_gpl_hash_color_spec_constants_fn)(const uint32_t *spec_values, uint32_t count);
typedef uint64_t (*BineGpuRender_gpl_hash_blend_state_fn)(const BineGpuGplFragmentOutputDesc *desc, uint32_t num_color_attachments);
typedef BineGpuVkPipeline (*BineGpuRender_gpl_get_or_create_vertex_input_fn)(BineGpuGplManagerHandle h, const BineGpuGplVertexInputKey *key, BineGpuVkPipelineCache cache, int32_t *out_miss);
typedef BineGpuVkPipeline (*BineGpuRender_gpl_get_or_create_pre_raster_fn)(BineGpuGplManagerHandle h, const BineGpuGplPreRasterKey *key, const BineGpuGplPreRasterDesc *desc, BineGpuVkPipelineCache cache, int32_t *out_miss);
typedef BineGpuVkPipeline (*BineGpuRender_gpl_get_or_create_fragment_shader_fn)(BineGpuGplManagerHandle h, const BineGpuGplFragmentShaderKey *key, const BineGpuGplFragmentShaderDesc *desc, BineGpuVkPipelineCache cache, int32_t *out_miss);
typedef BineGpuVkPipeline (*BineGpuRender_gpl_get_or_create_fragment_output_fn)(BineGpuGplManagerHandle h, const BineGpuGplFragmentOutputKey *key, const BineGpuGplFragmentOutputDesc *desc, BineGpuVkPipelineCache cache, int32_t *out_miss);
typedef BineGpuVkPipeline (*BineGpuRender_gpl_link_pipeline_fn)(BineGpuGplManagerHandle h, BineGpuVkPipeline vi, BineGpuVkPipeline pre_raster, BineGpuVkPipeline frag_shader, BineGpuVkPipeline frag_out, BineGpuVkPipelineLayout layout, BineGpuVkPipelineCache cache, int32_t optimized);
typedef BineGpuVkPipeline (*BineGpuRender_gpl_find_optimized_fn)(BineGpuGplManagerHandle h, const BineGpuGplFullPipelineKey *key);
typedef void (*BineGpuRender_gpl_store_optimized_fn)(BineGpuGplManagerHandle h, const BineGpuGplFullPipelineKey *key, BineGpuVkPipeline pipeline, int32_t take_ownership);
typedef void (*BineGpuRender_gpl_enqueue_lto_task_fn)(BineGpuGplManagerHandle h, BineGpuRenderVoidTaskFn task_fn, void *user_data, BineGpuRenderDestroyCtxFn destroy_fn);
typedef void (*BineGpuRender_gpl_retire_pipeline_fn)(BineGpuGplManagerHandle h, BineGpuVkPipeline pipeline, uint64_t retire_frame);
typedef void (*BineGpuRender_gpl_drain_retired_fn)(BineGpuGplManagerHandle h, uint64_t current_frame);
typedef int32_t (*BineGpuRender_gpl_get_stats_fn)(BineGpuGplManagerHandle h, BineGpuGplStats *out_stats);
typedef BineGpuGplPipelineCacheHandle (*BineGpuRender_gpl_pipeline_cache_create_fn)(void);
typedef void (*BineGpuRender_gpl_pipeline_cache_destroy_fn)(BineGpuGplPipelineCacheHandle h);
typedef BineGpuGplPipelineCacheHandle (*BineGpuRender_gpl_pipeline_cache_global_fn)(void);
typedef int32_t (*BineGpuRender_gpl_pipeline_cache_load_fn)(BineGpuGplPipelineCacheHandle h, const char *path_utf8, const BineGpuGplCacheKey *expected_key);
typedef int32_t (*BineGpuRender_gpl_pipeline_cache_save_fn)(BineGpuGplPipelineCacheHandle h, const char *path_utf8, const BineGpuGplCacheKey *key);
typedef int32_t (*BineGpuRender_gpl_pipeline_cache_save_if_dirty_fn)(BineGpuGplPipelineCacheHandle h, const char *path_utf8, const BineGpuGplCacheKey *key);
typedef int32_t (*BineGpuRender_gpl_pipeline_cache_record_fn)(BineGpuGplPipelineCacheHandle h, const BineGpuGplPipelineStateEntry *entry);
typedef void (*BineGpuRender_gpl_pipeline_cache_for_each_fn)(BineGpuGplPipelineCacheHandle h, BineGpuGplPipelineEntryVisitFn visit_fn, void *user_data);
typedef uint64_t (*BineGpuRender_gpl_pipeline_cache_count_fn)(BineGpuGplPipelineCacheHandle h);
typedef int32_t (*BineGpuRender_gpl_pipeline_cache_is_dirty_fn)(BineGpuGplPipelineCacheHandle h);
typedef void (*BineGpuRender_gpl_pipeline_cache_clear_fn)(BineGpuGplPipelineCacheHandle h);
typedef void (*BineGpuRender_gpl_spirv_cache_record_runtime_fn)(const BineGpuGplSpirvEntry *entry);
typedef int32_t (*BineGpuRender_gpl_spirv_cache_runtime_dirty_fn)(void);
typedef uint64_t (*BineGpuRender_gpl_spirv_cache_runtime_count_fn)(void);
typedef int32_t (*BineGpuRender_gpl_spirv_cache_save_runtime_if_dirty_fn)(const char *path_utf8, const BineGpuGplCacheKey *key);
typedef int32_t (*BineGpuRender_gpl_spirv_cache_is_header_valid_fn)(const char *path_utf8, const BineGpuGplCacheKey *expected_key);
typedef int32_t (*BineGpuRender_gpl_spirv_cache_load_fn)(const char *path_utf8, const BineGpuGplCacheKey *expected_key, BineGpuGplSpirvEntryVisitFn visit_fn, void *user_data);
typedef int32_t (*BineGpuRender_gpl_spirv_cache_save_fn)(const char *path_utf8, const BineGpuGplCacheKey *key, const BineGpuGplSpirvEntry *entries, uint32_t entry_count);
typedef BineGpuBlobStoreHandle (*BineGpuRender_blob_store_create_fn)(void);
typedef void (*BineGpuRender_blob_store_destroy_fn)(BineGpuBlobStoreHandle h);
typedef int32_t (*BineGpuRender_blob_store_open_fn)(BineGpuBlobStoreHandle h, const char *dir_utf8);
typedef void (*BineGpuRender_blob_store_close_fn)(BineGpuBlobStoreHandle h);
typedef void (*BineGpuRender_blob_store_clear_fn)(BineGpuBlobStoreHandle h);
typedef int32_t (*BineGpuRender_blob_store_save_fn)(BineGpuBlobStoreHandle h, const char *ext_utf8, const char *key_utf8, const uint8_t *bytes, uint64_t size);
typedef int32_t (*BineGpuRender_blob_store_load_fn)(BineGpuBlobStoreHandle h, const char *ext_utf8, const char *key_utf8, BineGpuBlobVisitFn visit_fn, void *user_data);
typedef void (*BineGpuRender_blob_store_for_each_fn)(BineGpuBlobStoreHandle h, const char *ext_utf8, BineGpuBlobVisitFn visit_fn, void *user_data);
typedef BineGpuSchedulerCoreHandle (*BineGpuRender_scheduler_core_create_fn)(const BineGpuSchedulerCoreConfig *cfg);
typedef void (*BineGpuRender_scheduler_core_destroy_fn)(BineGpuSchedulerCoreHandle h);
typedef void (*BineGpuRender_scheduler_core_set_renders_frames_fn)(BineGpuSchedulerCoreHandle h, int32_t renders_frames);
typedef int32_t (*BineGpuRender_scheduler_core_queue_submit_fn)(BineGpuSchedulerCoreHandle h, const BineGpuQueueSubmitDesc *desc);
typedef void (*BineGpuRender_scheduler_core_cmd_begin_rendering_fn)(BineGpuVkCommandBuffer cmdbuf, const BineGpuRenderingDesc *desc);
typedef void (*BineGpuRender_scheduler_core_cmd_end_rendering_fn)(BineGpuVkCommandBuffer cmdbuf, uint32_t crumb_stream, uint32_t crumb_id);
typedef void (*BineGpuRender_scheduler_core_note_host_copy_source_fn)(BineGpuSchedulerCoreHandle h, uint64_t address, uint64_t size, uint64_t *out_seq);
typedef int32_t (*BineGpuRender_scheduler_core_has_host_copy_overlap_fn)(BineGpuSchedulerCoreHandle h, uint64_t address, uint64_t size);
typedef uint64_t (*BineGpuRender_scheduler_core_current_host_copy_seq_fn)(BineGpuSchedulerCoreHandle h);
typedef void (*BineGpuRender_scheduler_core_mark_host_copies_done_fn)(BineGpuSchedulerCoreHandle h, uint64_t seen_seq);
typedef void (*BineGpuRender_scheduler_core_defer_operation_fn)(BineGpuSchedulerCoreHandle h, uint64_t gpu_tick, BineGpuRenderVoidTaskFn task_fn, void *user_data, BineGpuRenderDestroyCtxFn destroy_fn);
typedef uint32_t (*BineGpuRender_scheduler_core_pop_pending_operations_fn)(BineGpuSchedulerCoreHandle h, int32_t force_poll);
typedef uint32_t (*BineGpuRender_scheduler_core_pending_operation_count_fn)(BineGpuSchedulerCoreHandle h);
typedef void (*BineGpuRender_scheduler_core_defer_priority_operation_fn)(BineGpuSchedulerCoreHandle h, uint64_t gpu_tick, BineGpuRenderVoidTaskFn task_fn, void *user_data, BineGpuRenderDestroyCtxFn destroy_fn);
typedef void (*BineGpuRender_scheduler_core_defer_to_submission_fn)(BineGpuSchedulerCoreHandle h, uint64_t batch_seq, BineGpuRenderTickTaskFn task_fn, void *user_data, BineGpuRenderDestroyCtxFn destroy_fn);
typedef uint32_t (*BineGpuRender_scheduler_core_run_submission_deferred_fn)(BineGpuSchedulerCoreHandle h, const uint64_t *batch_seqs, const uint64_t *timeline_ticks, uint32_t batch_count);
typedef int32_t (*BineGpuRender_scheduler_core_note_submitted_fn)(BineGpuSchedulerCoreHandle h, uint64_t submitted_tick);
typedef uint64_t (*BineGpuRender_scheduler_core_submitted_tick_fn)(BineGpuSchedulerCoreHandle h);
typedef int32_t (*BineGpuRender_scheduler_core_has_urgent_waiters_fn)(BineGpuSchedulerCoreHandle h);
typedef void (*BineGpuRender_scheduler_core_wait_submitted_fn)(BineGpuSchedulerCoreHandle h, uint64_t target_tick, BineGpuDirectSubmitPoolHandle wake_pool);

typedef struct BineGpuRenderApi {
    uint32_t struct_size;
    uint32_t abi_version;

    /* 1. SubmitMutex & QueueMutex */
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_set_watchdog_diag_fn, submit_mutex_set_watchdog_diag);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_get_watchdog_diag_fn, submit_mutex_get_watchdog_diag);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_create_fn, submit_mutex_create);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_destroy_fn, submit_mutex_destroy);
    BINE_PTR_FIELD(BineGpuRender_queue_mutex_get_fn, queue_mutex_get);
    BINE_PTR_FIELD(BineGpuRender_scheduler_submit_mutex_get_fn, scheduler_submit_mutex_get);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_lock_fn, submit_mutex_lock);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_unlock_fn, submit_mutex_unlock);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_try_lock_fn, submit_mutex_try_lock);
    BINE_PTR_FIELD(BineGpuRender_submit_mutex_describe_fn, submit_mutex_describe);

    /* 2. SubmitOrderGate */
    BINE_PTR_FIELD(BineGpuRender_submit_order_create_fn, submit_order_create);
    BINE_PTR_FIELD(BineGpuRender_submit_order_destroy_fn, submit_order_destroy);
    BINE_PTR_FIELD(BineGpuRender_submit_order_enabled_fn, submit_order_enabled);
    BINE_PTR_FIELD(BineGpuRender_submit_order_lock_fn, submit_order_lock);
    BINE_PTR_FIELD(BineGpuRender_submit_order_unlock_fn, submit_order_unlock);

    /* 3. PendingGpuLabelTable & SubmitCoalescer */
    BINE_PTR_FIELD(BineGpuRender_label_table_create_fn, label_table_create);
    BINE_PTR_FIELD(BineGpuRender_label_table_destroy_fn, label_table_destroy);
    BINE_PTR_FIELD(BineGpuRender_label_table_record_fn, label_table_record);
    BINE_PTR_FIELD(BineGpuRender_label_table_lookup_latest_fn, label_table_lookup_latest);
    BINE_PTR_FIELD(BineGpuRender_label_table_clear_fn, label_table_clear);

    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_create_fn, submit_coalescer_create);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_destroy_fn, submit_coalescer_destroy);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_get_config_fn, submit_coalescer_get_config);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_record_gpu_label_fn, submit_coalescer_record_gpu_label);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_mark_cpu_boundary_mask_fn, submit_coalescer_mark_cpu_boundary_mask);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_get_cpu_boundary_flags_fn, submit_coalescer_get_cpu_boundary_flags);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_lookup_latest_gpu_label_fn, submit_coalescer_lookup_latest_gpu_label);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_on_tick_completed_fn, submit_coalescer_on_tick_completed);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_get_completed_tick_fn, submit_coalescer_get_completed_tick);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_has_unsubmitted_fn, submit_coalescer_has_unsubmitted);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_unsubmitted_gpu_label_count_fn, submit_coalescer_unsubmitted_gpu_label_count);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_unflushed_deadline_ns_fn, submit_coalescer_unflushed_deadline_ns);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_on_flushed_fn, submit_coalescer_on_flushed);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_note_flush_telemetry_fn, submit_coalescer_note_flush_telemetry);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_get_telemetry_fn, submit_coalescer_get_telemetry);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_set_pending_cpu_signals_fn, submit_coalescer_set_pending_cpu_signals);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_get_pending_cpu_signals_fn, submit_coalescer_get_pending_cpu_signals);
    BINE_PTR_FIELD(BineGpuRender_submit_coalescer_decide_boundary_fn, submit_coalescer_decide_boundary);

    /* 4. SubmitSync */
    BINE_PTR_FIELD(BineGpuRender_submit_sync_configure_fn, submit_sync_configure);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_enabled_fn, submit_sync_enabled);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_check_enabled_fn, submit_sync_check_enabled);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_note_timeline_fn, submit_sync_note_timeline);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_note_bind_signal_fn, submit_sync_note_bind_signal);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_note_bind_wait_fn, submit_sync_note_bind_wait);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_record_fn, submit_sync_record);
    BINE_PTR_FIELD(BineGpuRender_submit_sync_report_fn, submit_sync_report);

    /* 5. LowLatency (`VK_NV_low_latency2` / `VK_AMD_anti_lag`) */
    BINE_PTR_FIELD(BineGpuRender_low_latency_init_fn, low_latency_init);
    BINE_PTR_FIELD(BineGpuRender_low_latency_get_status_fn, low_latency_get_status);
    BINE_PTR_FIELD(BineGpuRender_low_latency_swapchain_created_fn, low_latency_swapchain_created);
    BINE_PTR_FIELD(BineGpuRender_low_latency_swapchain_destroying_fn, low_latency_swapchain_destroying);
    BINE_PTR_FIELD(BineGpuRender_low_latency_apply_mode_fn, low_latency_apply_mode);
    BINE_PTR_FIELD(BineGpuRender_low_latency_set_generated_presents_fn, low_latency_set_generated_presents);
    BINE_PTR_FIELD(BineGpuRender_low_latency_game_frame_start_fn, low_latency_game_frame_start);
    BINE_PTR_FIELD(BineGpuRender_low_latency_game_frame_end_fn, low_latency_game_frame_end);
    BINE_PTR_FIELD(BineGpuRender_low_latency_render_present_id_fn, low_latency_render_present_id);
    BINE_PTR_FIELD(BineGpuRender_low_latency_render_submit_start_fn, low_latency_render_submit_start);
    BINE_PTR_FIELD(BineGpuRender_low_latency_render_submit_end_fn, low_latency_render_submit_end);
    BINE_PTR_FIELD(BineGpuRender_low_latency_present_start_fn, low_latency_present_start);
    BINE_PTR_FIELD(BineGpuRender_low_latency_present_end_fn, low_latency_present_end);

    /* 6. SubmitLatencyTrace & DirectSubmitPool */
    BINE_PTR_FIELD(BineGpuRender_direct_submit_set_modes_fn, direct_submit_set_modes);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_get_modes_fn, direct_submit_get_modes);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_now_ns_fn, latency_trace_now_ns);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_record_us_fn, latency_trace_record_us);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_record_ns_fn, latency_trace_record_ns);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_note_submit_returned_ns_fn, latency_trace_note_submit_returned_ns);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_note_next_enqueue_ns_fn, latency_trace_note_next_enqueue_ns);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_take_snapshot_and_reset_fn, latency_trace_take_snapshot_and_reset);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_format_summary_fn, latency_trace_format_summary);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_on_flip_maybe_print_fn, latency_trace_on_flip_maybe_print);
    BINE_PTR_FIELD(BineGpuRender_latency_trace_reset_fn, latency_trace_reset);

    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_create_fn, direct_submit_pool_create);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_destroy_fn, direct_submit_pool_destroy);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_start_fn, direct_submit_pool_start);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_acquire_free_fn, direct_submit_pool_acquire_free);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_enqueue_fn, direct_submit_pool_enqueue);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_wake_fn, direct_submit_pool_wake);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_drain_fn, direct_submit_pool_drain);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_shutdown_fn, direct_submit_pool_shutdown);
    BINE_PTR_FIELD(BineGpuRender_direct_submit_pool_get_stats_fn, direct_submit_pool_get_stats);

    /* 7. GameSecondaries */
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_set_enabled_fn, game_secondaries_set_enabled);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_get_enabled_fn, game_secondaries_get_enabled);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_active_fn, game_secondaries_active);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_begin_fn, game_secondaries_begin);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_commit_or_discard_fn, game_secondaries_commit_or_discard);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_abort_fn, game_secondaries_abort);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_note_abort_fn, game_secondaries_note_abort);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_note_refused_fn, game_secondaries_note_refused);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_snapshot_fn, game_secondaries_snapshot);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_report_fn, game_secondaries_report);
    BINE_PTR_FIELD(BineGpuRender_game_secondaries_release_scheduler_fn, game_secondaries_release_scheduler);

    /* 8. Breadcrumbs */
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_configure_fn, breadcrumbs_configure);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_shared_state_fn, breadcrumbs_shared_state);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_new_stream_fn, breadcrumbs_new_stream);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_note_fn, breadcrumbs_note);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_note_pass_fn, breadcrumbs_note_pass);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_mark_fn, breadcrumbs_mark);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_args_slot_fn, breadcrumbs_args_slot);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_copy_args_fn, breadcrumbs_copy_args);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_report_device_lost_fn, breadcrumbs_report_device_lost);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_report_stuck_fn, breadcrumbs_report_stuck);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_report_unfinished_fn, breadcrumbs_report_unfinished);
    BINE_PTR_FIELD(BineGpuRender_breadcrumbs_print_progress_fn, breadcrumbs_print_progress);

    /* 9. Bindless Descriptor Engine */
    BINE_PTR_FIELD(BineGpuRender_bindless_init_fn, bindless_init);
    BINE_PTR_FIELD(BineGpuRender_bindless_shutdown_fn, bindless_shutdown);
    BINE_PTR_FIELD(BineGpuRender_bindless_shared_state_fn, bindless_shared_state);
    BINE_PTR_FIELD(BineGpuRender_bindless_acquire_image_fn, bindless_acquire_image);
    BINE_PTR_FIELD(BineGpuRender_bindless_acquire_external_image_fn, bindless_acquire_external_image);
    BINE_PTR_FIELD(BineGpuRender_bindless_acquire_sampler_fn, bindless_acquire_sampler);
    BINE_PTR_FIELD(BineGpuRender_bindless_release_view_fn, bindless_release_view);
    BINE_PTR_FIELD(BineGpuRender_bindless_release_external_view_fn, bindless_release_external_view);
    BINE_PTR_FIELD(BineGpuRender_bindless_release_sampler_fn, bindless_release_sampler);
    BINE_PTR_FIELD(BineGpuRender_bindless_notify_tick_fn, bindless_notify_tick);
    BINE_PTR_FIELD(BineGpuRender_bindless_notify_gpu_tick_fn, bindless_notify_gpu_tick);
    BINE_PTR_FIELD(BineGpuRender_bindless_note_recording_tick_fn, bindless_note_recording_tick);

    /* 10. GPL (`GplManager`, `GplPipelineStateCache`, `GplSpirvCache`) & DiskBlobStore */
    BINE_PTR_FIELD(BineGpuRender_gpl_manager_create_fn, gpl_manager_create);
    BINE_PTR_FIELD(BineGpuRender_gpl_manager_destroy_fn, gpl_manager_destroy);
    BINE_PTR_FIELD(BineGpuRender_gpl_manager_shutdown_fn, gpl_manager_shutdown);
    BINE_PTR_FIELD(BineGpuRender_gpl_manager_is_supported_fn, gpl_manager_is_supported);
    BINE_PTR_FIELD(BineGpuRender_gpl_manager_retains_lto_fn, gpl_manager_retains_lto);
    BINE_PTR_FIELD(BineGpuRender_gpl_hash_color_spec_constants_fn, gpl_hash_color_spec_constants);
    BINE_PTR_FIELD(BineGpuRender_gpl_hash_blend_state_fn, gpl_hash_blend_state);
    BINE_PTR_FIELD(BineGpuRender_gpl_get_or_create_vertex_input_fn, gpl_get_or_create_vertex_input);
    BINE_PTR_FIELD(BineGpuRender_gpl_get_or_create_pre_raster_fn, gpl_get_or_create_pre_raster);
    BINE_PTR_FIELD(BineGpuRender_gpl_get_or_create_fragment_shader_fn, gpl_get_or_create_fragment_shader);
    BINE_PTR_FIELD(BineGpuRender_gpl_get_or_create_fragment_output_fn, gpl_get_or_create_fragment_output);
    BINE_PTR_FIELD(BineGpuRender_gpl_link_pipeline_fn, gpl_link_pipeline);
    BINE_PTR_FIELD(BineGpuRender_gpl_find_optimized_fn, gpl_find_optimized);
    BINE_PTR_FIELD(BineGpuRender_gpl_store_optimized_fn, gpl_store_optimized);
    BINE_PTR_FIELD(BineGpuRender_gpl_enqueue_lto_task_fn, gpl_enqueue_lto_task);
    BINE_PTR_FIELD(BineGpuRender_gpl_retire_pipeline_fn, gpl_retire_pipeline);
    BINE_PTR_FIELD(BineGpuRender_gpl_drain_retired_fn, gpl_drain_retired);
    BINE_PTR_FIELD(BineGpuRender_gpl_get_stats_fn, gpl_get_stats);

    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_create_fn, gpl_pipeline_cache_create);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_destroy_fn, gpl_pipeline_cache_destroy);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_global_fn, gpl_pipeline_cache_global);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_load_fn, gpl_pipeline_cache_load);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_save_fn, gpl_pipeline_cache_save);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_save_if_dirty_fn, gpl_pipeline_cache_save_if_dirty);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_record_fn, gpl_pipeline_cache_record);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_for_each_fn, gpl_pipeline_cache_for_each);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_count_fn, gpl_pipeline_cache_count);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_is_dirty_fn, gpl_pipeline_cache_is_dirty);
    BINE_PTR_FIELD(BineGpuRender_gpl_pipeline_cache_clear_fn, gpl_pipeline_cache_clear);

    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_record_runtime_fn, gpl_spirv_cache_record_runtime);
    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_runtime_dirty_fn, gpl_spirv_cache_runtime_dirty);
    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_runtime_count_fn, gpl_spirv_cache_runtime_count);
    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_save_runtime_if_dirty_fn, gpl_spirv_cache_save_runtime_if_dirty);
    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_is_header_valid_fn, gpl_spirv_cache_is_header_valid);
    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_load_fn, gpl_spirv_cache_load);
    BINE_PTR_FIELD(BineGpuRender_gpl_spirv_cache_save_fn, gpl_spirv_cache_save);

    BINE_PTR_FIELD(BineGpuRender_blob_store_create_fn, blob_store_create);
    BINE_PTR_FIELD(BineGpuRender_blob_store_destroy_fn, blob_store_destroy);
    BINE_PTR_FIELD(BineGpuRender_blob_store_open_fn, blob_store_open);
    BINE_PTR_FIELD(BineGpuRender_blob_store_close_fn, blob_store_close);
    BINE_PTR_FIELD(BineGpuRender_blob_store_clear_fn, blob_store_clear);
    BINE_PTR_FIELD(BineGpuRender_blob_store_save_fn, blob_store_save);
    BINE_PTR_FIELD(BineGpuRender_blob_store_load_fn, blob_store_load);
    BINE_PTR_FIELD(BineGpuRender_blob_store_for_each_fn, blob_store_for_each);

    /* 11. Neutral SchedulerCore Mechanics */
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_create_fn, scheduler_core_create);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_destroy_fn, scheduler_core_destroy);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_set_renders_frames_fn, scheduler_core_set_renders_frames);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_queue_submit_fn, scheduler_core_queue_submit);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_cmd_begin_rendering_fn, scheduler_core_cmd_begin_rendering);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_cmd_end_rendering_fn, scheduler_core_cmd_end_rendering);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_note_host_copy_source_fn, scheduler_core_note_host_copy_source);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_has_host_copy_overlap_fn, scheduler_core_has_host_copy_overlap);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_current_host_copy_seq_fn, scheduler_core_current_host_copy_seq);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_mark_host_copies_done_fn, scheduler_core_mark_host_copies_done);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_defer_operation_fn, scheduler_core_defer_operation);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_pop_pending_operations_fn, scheduler_core_pop_pending_operations);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_pending_operation_count_fn, scheduler_core_pending_operation_count);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_defer_priority_operation_fn, scheduler_core_defer_priority_operation);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_defer_to_submission_fn, scheduler_core_defer_to_submission);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_run_submission_deferred_fn, scheduler_core_run_submission_deferred);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_note_submitted_fn, scheduler_core_note_submitted);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_submitted_tick_fn, scheduler_core_submitted_tick);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_has_urgent_waiters_fn, scheduler_core_has_urgent_waiters);
    BINE_PTR_FIELD(BineGpuRender_scheduler_core_wait_submitted_fn, scheduler_core_wait_submitted);
} BineGpuRenderApi;

/* 8 bytes header + 178 pointer slots * 8 bytes = 1432 bytes across 32-bit and 64-bit targets. */
BINE_STATIC_ASSERT(sizeof(BineGpuRenderApi) == 1432u,
                   "BineGpuRenderApi size must be 1432 bytes across 32/64-bit");
BINE_STATIC_ASSERT(offsetof(BineGpuRenderApi, submit_mutex_set_watchdog_diag) == 8u,
                   "BineGpuRenderApi first function pointer must sit at offset 8");

typedef const BineGpuRenderApi *(*BineGpuRenderGetApiFn)(void);

BINE_API_EXPORT const BineGpuRenderApi *bine_gpu_render_get_api(void);

static inline int bine_gpu_render_api_usable(const BineGpuRenderApi *api) {
    return api != NULL &&
           api->struct_size >= offsetof(BineGpuRenderApi, scheduler_core_wait_submitted) + 8u &&
           api->abi_version == BINE_GPU_RENDER_ABI_VERSION;
}

BINE_EXTERN_C_END

#endif /* BINE_GPU_RENDER_ABI_H */

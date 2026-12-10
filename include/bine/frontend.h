/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 Frontend <-> Core ABI (`include/bine/frontend.h`).
 *
 * Defines the binary contract between the platform-neutral bine core (`libbbgpu` / `libbine_core`)
 * and any platform/CPU frontend module (such as `bine-ps4` or an external frontend runtime):
 *   - `BineGuestMemoryOps`  : guest address validation, VMA/region/phys queries, write traps,
 *                             fault-recovery TLS slot, safe guest read/write, and memory hooks.
 *   - `BineGameHints`       : flat C99 per-title quirks and profile descriptors.
 *   - `BineModHostOps`      : mod enumeration, manifest status, and shader alias resolution.
 *   - `BineCommandSink`     : graphics/compute command and present/invalidate submission sink.
 *   - `BineCoreApi`         : core services handed to the frontend at `init()`.
 *   - `BineFrontendModule`  : versioned module vtable returned by `BineFrontendGetModule()`.
 *
 * All ABI structs are POD, start with `struct_size` and `abi_version`, avoid `bool` fields,
 * pad pointers to 8-byte slots via `BINE_PTR_FIELD`, and assert layout at compile time.
 */
#ifndef BINE_FRONTEND_H
#define BINE_FRONTEND_H

#include "base.h"

BINE_EXTERN_C_BEGIN

#define BINE_FRONTEND_ABI_VERSION 1u
#define BINE_FRONTEND_ENTRY_SYMBOL "BineFrontendGetModule"

typedef void (*BineGuestRangeCallback)(uint64_t address, uint64_t size);
typedef int (*BineGuestChunkAllocCallback)(uint64_t phys, uint64_t size);
typedef int (*BineGuestChunkImportCallback)(uint64_t phys, uint64_t size, void *pointer);

/* Guest memory protection flags matching PROT_READ/PROT_WRITE/PROT_EXEC. */
enum {
    BINE_PROT_NONE  = 0u,
    BINE_PROT_READ  = 1u << 0,
    BINE_PROT_WRITE = 1u << 1,
    BINE_PROT_EXEC  = 1u << 2
};

typedef int (*BineMemIsMappedFn)(uint64_t address, uint64_t size);
typedef int (*BineMemVmaInfoFn)(uint64_t address, int32_t *out_prot, int32_t *out_type,
                                uint64_t *out_end);
typedef int (*BineMemRegionInfoFn)(uint64_t address, uint64_t *out_start, uint64_t *out_end,
                                   int32_t *out_mapped);
typedef int (*BineMemDirectPhysFn)(uint64_t address, uint64_t *out_phys, uint64_t *out_end);
typedef const uint64_t *(*BineMemGenerationFn)(void);
typedef int (*BineMemPoolFdFn)(void);
typedef void (*BineMemSetTrapFn)(uint64_t address, uint64_t size, uint32_t reason, int32_t enable);
typedef uint32_t (*BineMemTrapReasonsFn)(uint64_t address);
typedef int (*BineMemTrapCoveredFn)(uint64_t address, uint64_t size);
typedef void **(*BineMemFaultRecoverSlotFn)(void);
typedef uint64_t (*BineMemTscFrequencyFn)(void);
typedef int (*BineMemReadGuestFn)(uint64_t address, void *out_data, uint64_t size);
typedef int (*BineMemWriteGuestFn)(uint64_t address, const void *data, uint64_t size);
typedef uint64_t (*BineMemClampRangeFn)(uint64_t address, uint64_t size);
typedef void (*BineMemReadBackingFn)(uint64_t address, void *out_data, uint64_t size);
typedef int (*BineMemWriteBackingFn)(uint64_t address, const void *data, uint64_t size);
typedef void *(*BineMemBackingPointerFn)(uint64_t phys);
typedef void (*BineMemGpuProtectFn)(uint64_t address, uint64_t size, int32_t read, int32_t write);
typedef void (*BineMemSetWriteWatchFn)(uint64_t address, uint64_t size, int32_t watch);
typedef void (*BineMemSetGpuHooksFn)(BineGuestRangeCallback map, BineGuestRangeCallback unmap,
                                     BineGuestRangeCallback invalidate);
typedef void (*BineMemSetRangeHookFn)(BineGuestRangeCallback hook);
typedef void (*BineMemSetChunkAllocFn)(BineGuestChunkAllocCallback alloc);
typedef void (*BineMemSetChunkWholeFn)(int32_t whole);
typedef void (*BineMemSetChunkPrivateFn)(BineGuestChunkImportCallback import_fn);
typedef void (*BineMemSetLazyFn)(int32_t lazy);
typedef void (*BineMemPhysRangeFn)(uint64_t phys, uint64_t size);
typedef void (*BineMemHostOnlyMaskFn)(uint64_t mask);

/* Guest memory interface replacing all direct `runtime_memory_*`, `runtime_fault_recover`,
 * and `runtime_tsc_frequency` symbol imports from `gpu/`. */
typedef struct BineGuestMemoryOps {
    uint32_t struct_size;
    uint32_t abi_version;

    /* Core address-space & physical backing queries (hot path: cache this table pointer). */
    BINE_PTR_FIELD(BineMemIsMappedFn, is_mapped);
    BINE_PTR_FIELD(BineMemVmaInfoFn, vma_info);
    BINE_PTR_FIELD(BineMemRegionInfoFn, region_info);
    BINE_PTR_FIELD(BineMemDirectPhysFn, direct_phys);
    BINE_PTR_FIELD(BineMemGenerationFn, memory_generation);
    BINE_PTR_FIELD(BineMemPoolFdFn, pool_fd);

    /* Page write traps & thread-local fault recovery slot (sigjmp_buf** cast to void**). */
    BINE_PTR_FIELD(BineMemSetTrapFn, set_trap);
    BINE_PTR_FIELD(BineMemTrapReasonsFn, trap_reasons);
    BINE_PTR_FIELD(BineMemTrapCoveredFn, trap_covered);
    BINE_PTR_FIELD(BineMemFaultRecoverSlotFn, fault_recover_slot);

    /* Clock & safe guest memory access. */
    BINE_PTR_FIELD(BineMemTscFrequencyFn, tsc_frequency);
    BINE_PTR_FIELD(BineMemReadGuestFn, read_guest);
    BINE_PTR_FIELD(BineMemWriteGuestFn, write_guest);

    /* Backing view & range clamping/protection. */
    BINE_PTR_FIELD(BineMemClampRangeFn, clamp_range);
    BINE_PTR_FIELD(BineMemReadBackingFn, read_backing);
    BINE_PTR_FIELD(BineMemWriteBackingFn, write_backing);
    BINE_PTR_FIELD(BineMemBackingPointerFn, backing_pointer);
    BINE_PTR_FIELD(BineMemGpuProtectFn, gpu_protect);
    BINE_PTR_FIELD(BineMemSetWriteWatchFn, set_write_watch);

    /* Host <-> frontend memory lifecycle hooks. */
    BINE_PTR_FIELD(BineMemSetGpuHooksFn, set_gpu_hooks);
    BINE_PTR_FIELD(BineMemSetRangeHookFn, set_note_write_hook);
    BINE_PTR_FIELD(BineMemSetRangeHookFn, set_cpu_write_hook);
    BINE_PTR_FIELD(BineMemSetRangeHookFn, set_chunk_bump_hook);
    BINE_PTR_FIELD(BineMemSetChunkAllocFn, set_guest_chunk_allocator);
    BINE_PTR_FIELD(BineMemSetChunkWholeFn, set_guest_chunk_whole);
    BINE_PTR_FIELD(BineMemSetChunkPrivateFn, set_guest_chunk_private);
    BINE_PTR_FIELD(BineMemSetRangeHookFn, set_guest_chunk_free);
    BINE_PTR_FIELD(BineMemSetLazyFn, set_guest_lazy);
    BINE_PTR_FIELD(BineMemPhysRangeFn, note_pinned);
    BINE_PTR_FIELD(BineMemPhysRangeFn, discard_direct);
    BINE_PTR_FIELD(BineMemHostOnlyMaskFn, set_host_only_allocations);
    BINE_PTR_FIELD(void *, user_data);
} BineGuestMemoryOps;

BINE_STATIC_ASSERT(sizeof(BineGuestMemoryOps) == 264u, "BineGuestMemoryOps must be 264 bytes");
BINE_STATIC_ASSERT(offsetof(BineGuestMemoryOps, is_mapped) == 8u,
                   "BineGuestMemoryOps::is_mapped must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineGuestMemoryOps, fault_recover_slot) == 80u,
                   "BineGuestMemoryOps::fault_recover_slot must be at offset 80");
BINE_STATIC_ASSERT(offsetof(BineGuestMemoryOps, tsc_frequency) == 88u,
                   "BineGuestMemoryOps::tsc_frequency must be at offset 88");
BINE_STATIC_ASSERT(offsetof(BineGuestMemoryOps, user_data) == 256u,
                   "BineGuestMemoryOps::user_data must be at offset 256");

/* Flat C99 descriptors carried inside BineGameHints (replaces direct #include "game_profile.h"). */
typedef struct BineGuestCodeRange {
    uint64_t begin;
    uint64_t end;
} BineGuestCodeRange;

BINE_STATIC_ASSERT(sizeof(BineGuestCodeRange) == 16u, "BineGuestCodeRange must be 16 bytes");

typedef struct BineNamedCodeDesc {
    BINE_PTR_FIELD(const char *, name);
    BINE_PTR_FIELD(const char *, signature);
} BineNamedCodeDesc;

BINE_STATIC_ASSERT(sizeof(BineNamedCodeDesc) == 16u, "BineNamedCodeDesc must be 16 bytes");

typedef struct BineReplacementShaderDesc {
    uint64_t pgm_hash;
    BINE_PTR_FIELD(const char *, env);
    BINE_PTR_FIELD(const char *, name);
    BINE_PTR_FIELD(const uint32_t *, spirv);
    uint64_t spirv_words;
    uint64_t expected_buffers;
    BINE_PTR_FIELD(const char *, verify_env);
    BINE_PTR_FIELD(const uint32_t *, verify_spirv);
    uint64_t verify_words;
} BineReplacementShaderDesc;

BINE_STATIC_ASSERT(sizeof(BineReplacementShaderDesc) == 72u,
                   "BineReplacementShaderDesc must be 72 bytes");

typedef struct BineGameHookServices {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGuestRangeCallback, fresh_range);
    BINE_PTR_FIELD(BineGuestRangeCallback, dead_range);
    BINE_PTR_FIELD(BineGuestRangeCallback, live_range);
    BINE_PTR_FIELD(void *, user_data);
} BineGameHookServices;

BINE_STATIC_ASSERT(sizeof(BineGameHookServices) == 40u, "BineGameHookServices must be 40 bytes");

typedef void (*BineGameInstallHooksFn)(const BineGameHookServices *services);
typedef int (*BineGameIsDynamicWriterFn)(uint64_t guest_rip);

/* Bitflags for BineGameHints::flags. */
typedef uint64_t BineGameHintFlags;
enum {
    BINE_HINT_NONE                  = 0ull,
    BINE_HINT_ACTIVE                = 1ull << 0,
    BINE_HINT_SHADER_V2_COMPUTE     = 1ull << 1,
    BINE_HINT_CAMERA_ASPECT         = 1ull << 2,
    BINE_HINT_DISPLAY_FSR1          = 1ull << 3,
    BINE_HINT_DISPLAY_BGRA          = 1ull << 4,
    BINE_HINT_INDIRECT_DRAW_GUARD   = 1ull << 5,
    BINE_HINT_V2_DEFER_LANE_SELECT  = 1ull << 6,
    BINE_HINT_V2_LANE_REGIONS       = 1ull << 7,
    BINE_HINT_HAS_V2_DEFER_LANE_SEL = 1ull << 8,
    BINE_HINT_HAS_V2_LANE_REGIONS   = 1ull << 9
};

/* Platform/title hints supplied by the frontend to the core via BineCoreApi::set_game_hints. */
typedef struct BineGameHints {
    uint32_t struct_size;
    uint32_t abi_version;
    char title_id[32];
    char region[16];
    char profile_name[64];
    uint64_t flags; /* BineGameHintFlags */
    uint64_t buffer_copy_shader;
    uint64_t host_only_allocations;
    uint32_t dynamic_writer_count;
    uint32_t replacement_shader_count;
    uint32_t mod_function_count;
    uint32_t render_quirks;
    uint32_t upscale_quirks;
    uint32_t buffer_quirks;
    uint32_t texture_quirks;
    uint32_t shadow_quirks;
    uint32_t memory_quirks;
    uint32_t reserved;
    BINE_PTR_FIELD(const BineGuestCodeRange *, dynamic_writers);
    BINE_PTR_FIELD(const BineReplacementShaderDesc *, replacement_shaders);
    BINE_PTR_FIELD(const BineNamedCodeDesc *, mod_functions);
    BINE_PTR_FIELD(BineGameInstallHooksFn, install_hooks);
    BINE_PTR_FIELD(BineGameIsDynamicWriterFn, is_dynamic_writer);
    BINE_PTR_FIELD(void *, user_data);
} BineGameHints;

BINE_STATIC_ASSERT(sizeof(BineGameHints) == 232u, "BineGameHints must be 232 bytes");
BINE_STATIC_ASSERT(offsetof(BineGameHints, flags) == 120u,
                   "BineGameHints::flags must be at offset 120");
BINE_STATIC_ASSERT(offsetof(BineGameHints, dynamic_writers) == 184u,
                   "BineGameHints::dynamic_writers must be at offset 184");
BINE_STATIC_ASSERT(offsetof(BineGameHints, user_data) == 224u,
                   "BineGameHints::user_data must be at offset 224");

typedef const char *(*BineModGlobalStrFn)(void);
typedef int (*BineModGlobalIntFn)(void);
typedef const char *(*BineModIndexStrFn)(int index);
typedef int (*BineModIndexIntFn)(int index);
typedef int (*BineModSetEnabledFn)(int index, int enabled);
typedef int (*BineModMoveFn)(int index, int delta);
typedef int (*BineModConflictFn)(int index, char *path, size_t path_size, char *loser,
                                 size_t loser_size, char *winner, size_t winner_size);
typedef int (*BineModResolveAliasFn)(const char *alias, const char *stage, uint64_t *out_hash);

/* Mod host interface replacing direct `runtime_mods_*` calls across `gpu/`. */
typedef struct BineModHostOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineModGlobalStrFn, mods_root);
    BINE_PTR_FIELD(BineModGlobalIntFn, mods_count);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_folder);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_name);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_content_root);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_version);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_author);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_description);
    BINE_PTR_FIELD(BineModIndexStrFn, mods_status);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_enabled);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_usable);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_locked);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_applied);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_movable);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_priority);
    BINE_PTR_FIELD(BineModIndexIntFn, mods_files);
    BINE_PTR_FIELD(BineModSetEnabledFn, mods_set_enabled);
    BINE_PTR_FIELD(BineModMoveFn, mods_move);
    BINE_PTR_FIELD(BineModGlobalIntFn, mods_changed);
    BINE_PTR_FIELD(BineModGlobalIntFn, mods_conflict_count);
    BINE_PTR_FIELD(BineModConflictFn, mods_conflict);
    BINE_PTR_FIELD(BineModResolveAliasFn, resolve_shader_alias);
    BINE_PTR_FIELD(void *, user_data);
} BineModHostOps;

BINE_STATIC_ASSERT(sizeof(BineModHostOps) == 192u, "BineModHostOps must be 192 bytes");
BINE_STATIC_ASSERT(offsetof(BineModHostOps, mods_root) == 8u,
                   "BineModHostOps::mods_root must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineModHostOps, resolve_shader_alias) == 176u,
                   "BineModHostOps::resolve_shader_alias must be at offset 176");
BINE_STATIC_ASSERT(offsetof(BineModHostOps, user_data) == 184u,
                   "BineModHostOps::user_data must be at offset 184");

typedef int (*BineSinkSubmitGfxFn)(void *user_data, uint64_t cmd_addr, uint32_t dwords,
                                   uint32_t flags);
typedef int (*BineSinkSubmitComputeFn)(void *user_data, uint32_t queue_id, uint64_t cmd_addr,
                                       uint32_t dwords, uint32_t flags);
typedef int (*BineSinkPresentFn)(void *user_data, uint32_t buffer_index, uint64_t flip_arg,
                                 uint32_t flags);
typedef void (*BineSinkRangeFn)(void *user_data, uint64_t address, uint64_t size);

/* Frontend -> core command submission / memory coherence sink. */
typedef struct BineCommandSink {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineSinkSubmitGfxFn, submit_gfx);
    BINE_PTR_FIELD(BineSinkSubmitComputeFn, submit_compute);
    BINE_PTR_FIELD(BineSinkPresentFn, present);
    BINE_PTR_FIELD(BineSinkRangeFn, invalidate_memory);
    BINE_PTR_FIELD(BineSinkRangeFn, note_asset_write);
    BINE_PTR_FIELD(BineSinkRangeFn, on_cpu_write);
    BINE_PTR_FIELD(void *, user_data);
} BineCommandSink;

BINE_STATIC_ASSERT(sizeof(BineCommandSink) == 64u, "BineCommandSink must be 64 bytes");
BINE_STATIC_ASSERT(offsetof(BineCommandSink, submit_gfx) == 8u,
                   "BineCommandSink::submit_gfx must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineCommandSink, user_data) == 56u,
                   "BineCommandSink::user_data must be at offset 56");

typedef uint64_t (*BineRtU64Fn)(void);
typedef int32_t *(*BineRtErrnoPtrFn)(void);
typedef void (*BineRtAttachThreadFn)(const char *name);
typedef const volatile int32_t *(*BineRtRestartingPtrFn)(void);
typedef void (*BineRtFaultWaitFn)(const char *what);
typedef void (*BineRtRewatchWriteNowFn)(uint64_t address);
typedef void (*BineRtVoidFn)(void);
typedef int (*BineRtHostPathFn)(const char *guest, char *out, size_t size);
typedef int (*BineRtPadPromptFn)(const char *name, int prefer_mouse, char *label, int size);
typedef uint32_t (*BineRtU32Fn)(void);
typedef int (*BineRtIntFn)(void);
typedef void (*BineRtSleepStatsFn)(uint64_t *calls, uint64_t *ns);
typedef void (*BineRtTrapStatsFn)(uint64_t *wait_ns, uint64_t *apply_ns, uint64_t *calls,
                                  uint64_t *bytes);
typedef void (*BineRtWaitReportFn)(double frames);
typedef const uint64_t *(*BineRtU64PtrFn)(void);
typedef void *(*BineRtLowMapFn)(size_t size, int prot);

/* Runtime auxiliary services shared across the host/frontend boundary. */
typedef struct BineRuntimeServices {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineRtU64Fn, process_time_us);
    BINE_PTR_FIELD(BineRtU64Fn, process_time_counter);
    BINE_PTR_FIELD(BineRtErrnoPtrFn, guest_errno_ptr);
    BINE_PTR_FIELD(BineRtAttachThreadFn, thread_attach_host);
    BINE_PTR_FIELD(BineRtRestartingPtrFn, restarting_ptr);
    BINE_PTR_FIELD(BineRtFaultWaitFn, fault_wait);
    BINE_PTR_FIELD(BineRtRewatchWriteNowFn, rewatch_write_now);
    BINE_PTR_FIELD(BineRtVoidFn, rewatch_report);
    BINE_PTR_FIELD(BineRtHostPathFn, file_host_path);
    BINE_PTR_FIELD(BineRtPadPromptFn, pad_prompt);
    BINE_PTR_FIELD(BineRtU32Fn, pad_prompt_generation);
    BINE_PTR_FIELD(BineRtIntFn, pad_prompt_device);
    BINE_PTR_FIELD(BineRtIntFn, pad_mouse_look);
    BINE_PTR_FIELD(BineRtIntFn, pad_steam_only);
    BINE_PTR_FIELD(BineRtU64Fn, heap_growths);
    BINE_PTR_FIELD(BineRtSleepStatsFn, sleep_stats);
    BINE_PTR_FIELD(BineRtTrapStatsFn, trap_stats);
    BINE_PTR_FIELD(BineRtWaitReportFn, wait_report);
    BINE_PTR_FIELD(BineRtU64PtrFn, disabled_optimizations_ptr);
    BINE_PTR_FIELD(BineRtU64PtrFn, experiment_bits_ptr);
    BINE_PTR_FIELD(BineRtLowMapFn, low_map);
    BINE_PTR_FIELD(BineRtVoidFn, restart);
    BINE_PTR_FIELD(void *, reserved_aux_lights);
    BINE_PTR_FIELD(void *, user_data);
} BineRuntimeServices;

BINE_STATIC_ASSERT(sizeof(BineRuntimeServices) == 200u, "BineRuntimeServices must be 200 bytes");
BINE_STATIC_ASSERT(offsetof(BineRuntimeServices, process_time_us) == 8u,
                   "BineRuntimeServices::process_time_us must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineRuntimeServices, user_data) == 192u,
                   "BineRuntimeServices::user_data must be at offset 192");

typedef void (*BineCoreRegisterDevHostFn)(void);
typedef int (*BineAccessViolationCallbackFn)(void *ucontext, void *fault_address);

typedef const char *(*BineSysGetStrFn)(void);
typedef uint32_t (*BineSysGetU32Fn)(void);
typedef void (*BineSysLoadKnowledgeFn)(const char *serial, const char *profile_name);
typedef int (*BineSysResolveAliasFn)(const char *alias, const char *stage, uint64_t *out_hash);
typedef void (*BineSysRegisterAvHandlerFn)(BineAccessViolationCallbackFn fn, uint32_t priority);
typedef void (*BineSysInvalidateMemFn)(uint64_t address, uint64_t size);
typedef int (*BineSysWriteMemFn)(uint64_t address, const void *data, uint64_t size);
typedef int (*BineSysReadMemFn)(uint64_t address, void *data, uint64_t size);

enum {
    BINE_PSF_FLAG_SUPPORT_HDR       = 1u << 0,
    BINE_EMU_FLAG_UNCAPPED_VBLANK   = 1u << 0,
    BINE_EMU_FLAG_VK_GUEST_MARKERS  = 1u << 1,
    BINE_EMU_FLAG_COPY_GPU_BUFFERS  = 1u << 2,
};

/* Host system / configuration / memory-backing queries provided to standalone frontends. */
typedef struct BineHostSystemOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineSysGetStrFn, get_user_cache_dir);
    BINE_PTR_FIELD(BineSysGetStrFn, get_game_serial);
    BINE_PTR_FIELD(BineSysGetU32Fn, get_psf_flags);
    BINE_PTR_FIELD(BineSysGetU32Fn, get_vblank_frequency);
    BINE_PTR_FIELD(BineSysGetU32Fn, get_frame_limit);
    BINE_PTR_FIELD(BineSysGetU32Fn, get_internal_width);
    BINE_PTR_FIELD(BineSysGetU32Fn, get_internal_height);
    BINE_PTR_FIELD(BineSysGetU32Fn, get_emulator_flags);
    BINE_PTR_FIELD(BineSysLoadKnowledgeFn, load_knowledge);
    BINE_PTR_FIELD(BineSysResolveAliasFn, resolve_shader_alias);
    BINE_PTR_FIELD(BineSysRegisterAvHandlerFn, register_av_handler);
    BINE_PTR_FIELD(BineSysInvalidateMemFn, invalidate_gpu_memory);
    BINE_PTR_FIELD(BineSysWriteMemFn, try_write_backing);
    BINE_PTR_FIELD(BineSysReadMemFn, copy_sparse_memory);
    BINE_PTR_FIELD(BineSysGetStrFn, get_present_mode);
    BINE_PTR_FIELD(void *, user_data);
} BineHostSystemOps;

BINE_STATIC_ASSERT(sizeof(BineHostSystemOps) == 136u, "BineHostSystemOps must be 136 bytes");

typedef void (*BineCoreLogMessageFn)(uint32_t level, const char *category, const char *file,
                                     uint32_t line, const char *message);
typedef int (*BineCoreGetEnvBoolFn)(const char *name, int default_value);
typedef int64_t (*BineCoreGetEnvIntFn)(const char *name, int64_t fallback);
typedef const char *(*BineCoreGetEnvStrFn)(const char *name);
typedef int (*BineCoreExperimentBitFn)(uint64_t bit);
typedef int (*BineCoreSetGameHintsFn)(const BineGameHints *hints);
typedef int (*BineCoreRegisterGuestMemoryFn)(const BineGuestMemoryOps *ops);
typedef int (*BineCoreRegisterModHostFn)(const BineModHostOps *ops);
typedef int (*BineCoreNotifyTrophyFn)(int32_t trophy_id, const char *title, const char *detail);
typedef int (*BineCoreRegisterDevHostFn2)(const void *dev_host_api);

/* ---- Extended C99 host contracts for zero-reverse-include frontend split (Phase 2B) ---- */

typedef struct BineOutputSize {
    int32_t width;
    int32_t height;
} BineOutputSize;
BINE_STATIC_ASSERT(sizeof(BineOutputSize) == 8u, "BineOutputSize must be 8 bytes");

typedef struct BineLayerSourceSpan {
    BINE_PTR_FIELD(const void *, source);
    uint64_t offset;
    uint64_t base;
    uint64_t size;
    uint64_t valid_version;
    uint32_t kind;     /* 0 = None, 1 = Guest, 2 = Mirror */
    uint32_t resolved; /* non-zero if found in single source */
} BineLayerSourceSpan;
BINE_STATIC_ASSERT(sizeof(BineLayerSourceSpan) == 48u, "BineLayerSourceSpan must be 48 bytes");

typedef int32_t (*BineCoherenceBoolFn)(void);
typedef int32_t (*BineCoherenceRangeBoolFn)(uint64_t address, uint64_t size);
typedef void (*BineCoherenceRangeVoidFn)(uint64_t address, uint64_t size);
typedef void (*BineCoherenceVoidFn)(void);
typedef uint64_t (*BineLayerValidVersionFn)(void);
typedef void (*BineLayerLookupFn)(uint64_t va, uint64_t size, BineLayerSourceSpan *out_span);

typedef struct BineCoherenceOps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t chunk_shift;
    uint32_t reserved0;
    uint64_t chunk_limit;
    BINE_PTR_FIELD(const volatile uint32_t * const *, chunk_epoch_table);
    BINE_PTR_FIELD(const volatile uint64_t *, cpu_change_epoch);
    BINE_PTR_FIELD(const volatile int32_t *, chunk_epoch_mode); /* 0=Off, 1=Shadow, 2=On */
    BINE_PTR_FIELD(BineCoherenceRangeBoolFn, chunk_trapped);
    BINE_PTR_FIELD(BineCoherenceRangeVoidFn, chunk_bump);
    BINE_PTR_FIELD(BineCoherenceVoidFn, chunk_init);
    BINE_PTR_FIELD(BineCoherenceBoolFn, writer_census_enabled);
    BINE_PTR_FIELD(BineCoherenceRangeVoidFn, writer_census_note_object);
    BINE_PTR_FIELD(BineCoherenceVoidFn, writer_census_report);
    BINE_PTR_FIELD(BineCoherenceVoidFn, fault_sites_report);
    BINE_PTR_FIELD(BineLayerLookupFn, layer_lookup_in_place);
    BINE_PTR_FIELD(BineLayerValidVersionFn, layer_valid_version);
    BINE_PTR_FIELD(void *, user_data);
} BineCoherenceOps;
BINE_STATIC_ASSERT(sizeof(BineCoherenceOps) == 128u, "BineCoherenceOps must be 128 bytes");

enum BineStatCounterId {
    BINE_STAT_DRAWS = 0,
    BINE_STAT_DISPATCHES,
    BINE_STAT_SUBMISSIONS,
    BINE_STAT_SPAN_DRAWS,
    BINE_STAT_V2_DRAWS,
    BINE_STAT_EOP_DECODED,
    BINE_STAT_EOP_WRITTEN,
    BINE_STAT_GPU_LABELS,
    BINE_STAT_SUBMITS_ALLOWED_QUERIES,
    BINE_STAT_SUBMITS_REFUSED,
    BINE_STAT_SUBMIT_DONE_CALLS,
    BINE_STAT_GNM_FRAME_WAITS,
    BINE_STAT_GNM_FRAME_WAIT_NS,
    BINE_STAT_ASC_SUBMITS,
    BINE_STAT_ASC_DISPATCHES,
    BINE_STAT_ASC_WAITS,
    BINE_STAT_ASC_WAIT_BLOCKS,
    BINE_STAT_ASC_SEM_SIGNALS,
    BINE_STAT_ASC_SEM_WAITS,
    BINE_STAT_ASC_RELEASES,
    BINE_STAT_ASC_ACQUIRES,
    BINE_STAT_ASC_QUEUE_SUBMITS,
    BINE_STAT_ASC_QUEUE_DISPATCHES,
    BINE_STAT_ASC_QUEUE_WAITS,
    BINE_STAT_ASC_QUEUE_WAIT_BLOCKS,
    BINE_STAT_ASC_QUEUE_SEM_SIGNALS,
    BINE_STAT_ASC_QUEUE_SEM_WAITS,
    BINE_STAT_ASC_QUEUE_RELEASES,
    BINE_STAT_GUEST_SUBMIT_STAMP,
    BINE_STAT_STARTED_SUBMIT_STAMP,
    BINE_STAT_RANGE_ALLOCATORS,
    BINE_STAT_RANGE_LIVE,
    BINE_STAT_RANGE_BYTES,
    BINE_STAT_GPU_FRAMES,
    BINE_STAT_GPU_USER_US,
    BINE_STAT_GPU_SYS_US,
    BINE_STAT_GPU_VOL_SWITCHES,
    BINE_STAT_GPU_INVOL_SWITCHES,
    BINE_STAT_GPU_THREAD_CLOCK,
    BINE_STAT_GPU_RANGE_ALLOCS,
    BINE_STAT_GPU_RANGE_ALLOC_BYTES,
    BINE_STAT_FRAME_NUMBER,
    BINE_STAT_GPU_MINOR_FAULTS,
    BINE_STAT_ENABLED,
    BINE_STAT_GPU_IDLE_NS,
    BINE_STAT_COUNT
};

typedef struct BineFrameStatsSnapshot {
    uint64_t protect_calls;
    uint64_t protect_pages;
    uint64_t protect_revoke_calls;
    uint64_t protect_revoke_pages;
    uint64_t gpu_minor_faults;
    uint64_t gpu_signal_faults;
    uint64_t t_copy_cpu;
    uint64_t copy_sys_us;
    uint64_t copy_minflt;
    uint64_t read_faults;
    uint64_t t_read_faults;
    uint64_t t_write_faults;
    uint64_t t_copy;
    uint64_t copy_bytes;
    uint64_t t_resident;
    uint64_t t_protect;
    uint64_t t_image_create;
    uint64_t t_refresh;
    uint64_t t_staging;
    uint64_t t_host_wait;
    uint64_t draws;
    uint64_t dispatches;
    uint64_t submissions;
    uint64_t span_draws;
    uint64_t v2_draws;
    uint64_t gpu_sys_us;
    uint64_t gpu_user_us;
    uint64_t gpu_invol_switches;
    uint64_t gpu_vol_switches;
    uint64_t images_registered;
    uint64_t image_upload_bytes;
    uint64_t buffer_upload_bytes;
    uint64_t t_vk_submit;
    uint64_t n_vk_submit;
    uint64_t t_img_create;
    uint64_t t_img_alloc;
    uint64_t t_img_bind;
    uint64_t t_vk_alloc;
    uint64_t t_vk_free;
    uint64_t n_vk_alloc;
    uint64_t n_vk_free;
    uint64_t device_alloc_bytes;
    uint64_t device_free_bytes;
    uint64_t vk_image_bytes;
    uint64_t live_image_bytes;
    uint64_t live_images;
    uint64_t residency_alloc_bytes;
    uint64_t residency_unused_bytes;
    uint64_t vram_idle_bytes;
    uint64_t vram_unmapped_bytes;
    uint64_t vram_chunks_freed_bytes;
    uint64_t residency_chunk_count;
    uint64_t evacuations;
    uint64_t evac_kept_gpu;
    uint64_t evac_kept_other;
    uint64_t gc_used_bytes;
    uint64_t gc_trigger_bytes;
    uint64_t gc_freed_images;
    uint64_t gc_kept_images;
    uint64_t layer_mprotects;
    uint64_t layer_entries_written;
    uint64_t t_layer[12];
    uint64_t tick_wait_ns;
    uint64_t present_wait_ns;
    uint64_t present_call_ns;
    uint64_t bb_compiles;
    uint64_t bb_compile_ns;
    uint64_t direct_recordings;
    uint64_t tracker_faults;
    int64_t hot_pages;
    uint64_t v2_bindless_draws;
    uint64_t v2_bindless_stable_draws;
    uint64_t v2_bindless_relayouts;
    uint64_t v2_bindless_pool_full;
    uint64_t v2_bindless_refusals[16];
    uint64_t v2_bindless_image_misses[6];
    uint64_t v2_bindless_stale_retire_img;
    uint64_t v2_bindless_stale_retire_smp;
    uint64_t v2_bindless_stale_retire_live;
    uint64_t gpu_idle_ns;
    uint64_t sync_recording_ns;
    uint64_t host_copies_wait_ns;
    uint64_t host_copy_waits;
    uint64_t host_copy_waits_skipped;
    uint64_t copy_threads_wait_ns;
    uint64_t frame_pool_wait_ns;
    uint64_t reduced_draws;
    uint64_t scene_draws;
    uint64_t gpl_fast_links;
    uint64_t gpl_fast_link_total_ns;
    uint64_t gpl_optimized_links;
    uint64_t gpl_optimized_hits;
    uint64_t gpl_optimized_link_total_ns;
    uint64_t gpl_pre_raster_hits;
    uint64_t gpl_pre_raster_misses;
    uint64_t gpl_fs_hits;
    uint64_t gpl_fs_misses;
    uint64_t gpl_lib_hits;
    uint64_t gpl_lib_misses;
    uint64_t v2_ready_draws;
    uint64_t v2_ready_index_pushed;
    uint64_t v2_ready_index_fallback;
    uint64_t v2_ready_index_mismatch;
    uint64_t v2_table_draws;
    uint64_t v2_table_full_draws;
    uint64_t multi_draw_batches;
    uint64_t multi_draw_merged;
    uint64_t dedup_pipe;
    uint64_t dedup_push;
    uint64_t dedup_set0;
    uint64_t dedup_vi;
    uint64_t dedup_vb;
    uint64_t dedup_ib;
    uint64_t cpu_write_notes;
    uint64_t cpu_write_note_bytes;
    uint64_t fast_writer_faults;
    uint64_t geometry_draws;
    uint64_t vertex_bytes[2];
    uint64_t index_bytes[2];
    uint64_t bound_in_place_bytes;
    uint64_t bound_in_place_written_bytes;
    uint64_t bound_vram_bytes;
    uint64_t gpu_data_updates;
    uint64_t copied_back_blocks;
    uint64_t readbacks;
    uint64_t late_vram_writes;
    uint64_t asc_queue_submits[64];
    uint64_t asc_queue_dispatches[64];
    uint64_t asc_queue_waits[64];
    uint64_t asc_queue_wait_blocks[64];
    uint64_t asc_queue_sem_signals[64];
    uint64_t asc_queue_sem_waits[64];
    uint64_t asc_queue_releases[64];
    uint64_t asc_dispatches;
    uint64_t asc_waits;
    uint64_t asc_wait_blocks;
    uint64_t asc_sem_signals;
    uint64_t asc_sem_waits;
    uint64_t asc_releases;
    uint64_t asc_acquires;
    uint64_t range_allocators[4];
    uint64_t range_live[4];
    uint64_t range_bytes[4];
    uint64_t submit_done_calls;
    uint64_t submits_allowed_queries;
    uint64_t submits_refused;
    uint64_t gnm_frame_waits;
    uint64_t gnm_frame_wait_ns;
    uint64_t asc_submits;
    uint64_t eop_decoded;
    uint64_t eop_written;
    uint64_t gpu_labels;
    uint64_t idle_flushes;
    uint64_t drain_flushes;
    uint64_t stream_submits;
    uint64_t game_vk_idle_flushes;
    uint64_t game_vk_idle_caps;
    uint64_t game_vk_idle_checks;
    uint64_t game_vk_idle_busy;
    uint64_t shadow_copies;
    uint64_t shadow_bytes;
    uint64_t write_shadow_copies;
    uint64_t write_shadow_bytes;
    uint64_t write_shadow_hits;
    uint64_t write_shadow_misses;
    uint64_t gpu_range_allocs;
    uint64_t gpu_range_alloc_bytes;
    uint64_t recorded_submissions;
    uint64_t recorded_segments;
    uint64_t vma_blocks;
    uint64_t vma_used;
    uint64_t vma_budget_used;
    uint64_t vma_budget_total;
    uint64_t section_a_decode_cycles;
    uint64_t section_b_packet_cycles;
    int32_t gpu_thread_clock;
    uint32_t ready_wanted;
    uint32_t ready_images_wanted;
    uint32_t ready_details_wanted;
} BineFrameStatsSnapshot;
BINE_STATIC_ASSERT((sizeof(BineFrameStatsSnapshot) % 8u) == 0u,
                   "BineFrameStatsSnapshot must be 8-byte aligned");

typedef int32_t (*BineTelIntFn)(void);
typedef uint32_t (*BineTelU32Fn)(void);
typedef void (*BineTelU32SetFn)(int32_t v);
typedef void (*BineTelU64Fn)(uint64_t v);
typedef void (*BineTimelineNoteFn)(uint32_t event, uint64_t arg, uint64_t arg2);
typedef void (*BineStatAddFn)(uint32_t stat_id, uint32_t index, uint64_t delta);
typedef void (*BineStatStoreU64Fn)(uint32_t stat_id, uint32_t index, uint64_t val);
typedef uint64_t (*BineStatLoadU64Fn)(uint32_t stat_id, uint32_t index);
typedef void (*BineStatStoreI32Fn)(uint32_t stat_id, int32_t val);
typedef void (*BineReadFrameStatsFn)(BineFrameStatsSnapshot *out, int32_t exchange_window);
typedef void (*BinePrintWindowReportsFn)(double window_s, uint32_t frames, int32_t include_ready_summary);

typedef struct BineTelemetryOps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t contributor_digest_a;
    uint64_t contributor_digest_b;
    uint64_t contributor_digest_c;
    uint64_t contributor_digest_d;
    BINE_PTR_FIELD(BineTelIntFn, sections_enabled);
    BINE_PTR_FIELD(volatile uint64_t *, sections_cycles);
    uint32_t sections_count;
    uint32_t reserved0;
    BINE_PTR_FIELD(BineTelU32SetFn, sections_set_command_thread);
    BINE_PTR_FIELD(BineTelU64Fn, sections_frame_end);
    BINE_PTR_FIELD(const volatile int32_t *, timeline_enabled);
    BINE_PTR_FIELD(BineTimelineNoteFn, timeline_note);
    BINE_PTR_FIELD(BineTelU32Fn, threads_available);
    BINE_PTR_FIELD(BineCoherenceVoidFn, threads_make_critical);
    BINE_PTR_FIELD(BineStatAddFn, stats_add);
    BINE_PTR_FIELD(BineStatStoreU64Fn, stats_store_u64);
    BINE_PTR_FIELD(BineStatLoadU64Fn, stats_load_u64);
    BINE_PTR_FIELD(BineStatStoreI32Fn, stats_store_i32);
    BINE_PTR_FIELD(BineReadFrameStatsFn, read_frame_stats);
    BINE_PTR_FIELD(BinePrintWindowReportsFn, print_window_reports);
    BINE_PTR_FIELD(void *, user_data);
} BineTelemetryOps;
BINE_STATIC_ASSERT(sizeof(BineTelemetryOps) == 168u, "BineTelemetryOps must be 168 bytes");

enum BineSettingKey {
    BINE_SET_MENU_LANGUAGE = 0,
    BINE_SET_MENU_LANGUAGE_CHOSEN,
    BINE_SET_UPSCALER,
    BINE_SET_PRESET,
    BINE_SET_SHARPEN,
    BINE_SET_SHARPNESS,
    BINE_SET_JITTER,
    BINE_SET_REACTIVE,
    BINE_SET_OBJECT_MOTION,
    BINE_SET_REACTIVE_SCALE,
    BINE_SET_REACTIVE_THRESHOLD,
    BINE_SET_REACTIVE_MAX,
    BINE_SET_DEBUG_VIEW,
    BINE_SET_SHOW_FPS,
    BINE_SET_VBAO,
    BINE_SET_LIGHT_GRID_OPT,
    BINE_SET_MODEL_LOD,
    BINE_SET_ANTI_ALIASING,
    BINE_SET_TEXTURE_QUALITY,
    BINE_SET_FSR4_MODEL,
    BINE_SET_FXAA_FORCED,
    BINE_SET_ASPECT,
    BINE_SET_OUTPUT_RES,
    BINE_SET_OUTPUT_AUTO,
    BINE_SET_LIVE_RESOLUTION,
    BINE_SET_FRAME_GENERATION,
    BINE_SET_FRAME_GEN_MULTIPLIER,
    BINE_SET_FRAME_GEN_SUPPORTED,
    BINE_SET_FRAME_GEN_RESTART,
    BINE_SET_SCENE_PROXIES,
    BINE_SET_DLSSG_MAX_MULT,
    BINE_SET_LOW_LATENCY,
    BINE_SET_LOW_LATENCY_SUPPORTED,
    BINE_SET_LOW_LATENCY_BACKEND,
    BINE_SET_GAME_FPS,
    BINE_SET_FRAME_GEN_NOW,
    BINE_SET_FSR4_SUPPORTED,
    BINE_SET_UPSCALER_EXTENDED_CAP,
    BINE_SET_FSR_AMD_SUPPORTED,
    BINE_SET_FG_AMD_SUPPORTED,
    BINE_SET_DLSS_SUPPORTED,
    BINE_SET_FSR4_PROBLEM,
    BINE_SET_FSR_AMD_PROVIDER,
    BINE_SET_FG_AMD_PROVIDER,
    BINE_SET_FG_AMD_PROBLEM,
    BINE_SET_DLSS_PROBLEM,
    BINE_SET_FRAME_GEN_PROBLEM,
    BINE_SET_FSR4_MODELS_AVAILABLE,
    BINE_SET_FSR_AMD_MODELS,
    BINE_SET_FSR4_MODEL_ACTIVE
};

typedef int32_t (*BineSetGetI32Fn)(uint32_t key);
typedef void (*BineSetSetI32Fn)(uint32_t key, int32_t val);
typedef float (*BineSetGetF32Fn)(uint32_t key);
typedef void (*BineSetSetF32Fn)(uint32_t key, float val);
typedef const char *(*BineSetGetStrFn)(uint32_t key);
typedef int32_t (*BineSetGetEffectFn)(int32_t index);
typedef void (*BineSetSetEffectFn)(int32_t index, int32_t val);
typedef int32_t (*BineSetEffectInfoFn)(int32_t index, const char **out_key, const char **out_label,
                                       const char **out_label_ru, int32_t *out_default_on,
                                       int32_t *out_hot);
typedef const char *(*BineSetMenuTextFn)(const char *english, const char *russian);
typedef const char *(*BineSetNameIntFn)(int32_t val);
typedef int32_t (*BineSetIntFnInt)(int32_t val);
typedef int32_t (*BineSetGetOutputsFn)(int32_t aspect, BineOutputSize *out_sizes, int32_t max_count);
typedef BineOutputSize (*BineSetNearestOutFn)(int32_t aspect, BineOutputSize size);
typedef BineOutputSize (*BineSetCurrentOutFn)(void);
typedef int32_t (*BineSetSizeTextFn)(BineOutputSize size, char *out, uint32_t out_cap);
typedef void (*BineOverlayBannerFn)(const char *text);

typedef struct BineSettingsOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const volatile float *, camera_speed_ptr); /* 4 floats, 16B aligned */
    BINE_PTR_FIELD(BineSetGetI32Fn, get_i32);
    BINE_PTR_FIELD(BineSetSetI32Fn, set_i32);
    BINE_PTR_FIELD(BineSetGetF32Fn, get_f32);
    BINE_PTR_FIELD(BineSetSetF32Fn, set_f32);
    BINE_PTR_FIELD(BineSetGetEffectFn, get_effect);
    BINE_PTR_FIELD(BineSetSetEffectFn, set_effect);
    BINE_PTR_FIELD(BineSetGetStrFn, get_str);
    BINE_PTR_FIELD(BineCoherenceVoidFn, save);
    BINE_PTR_FIELD(BineCoherenceVoidFn, sync_aa);
    BINE_PTR_FIELD(BineSetMenuTextFn, menu_text);
    BINE_PTR_FIELD(BineSetNameIntFn, aspect_key);
    BINE_PTR_FIELD(BineSetIntFnInt, resolved_aspect);
    BINE_PTR_FIELD(BineSetGetOutputsFn, get_outputs);
    BINE_PTR_FIELD(BineSetNearestOutFn, nearest_output);
    BINE_PTR_FIELD(BineSetCurrentOutFn, current_output);
    BINE_PTR_FIELD(BineSetSizeTextFn, size_text);
    BINE_PTR_FIELD(BineSetNameIntFn, preset_name);
    BINE_PTR_FIELD(BineSetNameIntFn, upscaler_name);
    BINE_PTR_FIELD(BineSetNameIntFn, frame_gen_name);
    BINE_PTR_FIELD(BineSetNameIntFn, low_latency_name);
    BINE_PTR_FIELD(BineCoherenceBoolFn, effective_low_latency);
    BINE_PTR_FIELD(BineCoherenceBoolFn, render_preset);
    BINE_PTR_FIELD(BineCoherenceBoolFn, resolution_needs_restart);
    BINE_PTR_FIELD(BineCoherenceBoolFn, fixed_render_session);
    BINE_PTR_FIELD(BineCoherenceBoolFn, hybrid_session);
    BINE_PTR_FIELD(BineCoherenceBoolFn, overlay_captures_input);
    BINE_PTR_FIELD(BineCoherenceBoolFn, overlay_menu_open);
    BINE_PTR_FIELD(BineOverlayBannerFn, overlay_banner);
    BINE_PTR_FIELD(BineCoherenceBoolFn, effect_count);
    BINE_PTR_FIELD(BineSetEffectInfoFn, effect_info);
    BINE_PTR_FIELD(void *, user_data);
} BineSettingsOps;
BINE_STATIC_ASSERT(sizeof(BineSettingsOps) == 264u, "BineSettingsOps must be 264 bytes");

/* Ready / bind tables / GPL host ops. */
typedef struct BineReadyDescriptorBinding {
    uint8_t kind; /* 0=StorageBuffer, 1=Constants, 2=SampledImage, 3=StorageImage, 4=Sampler, 5=GdsBuffer, 6=BdaPageTable */
    uint8_t dwords;
    uint16_t usage;
    uint32_t slot;
    uint32_t binding;
    uint32_t table_mask;
    uint32_t nested_mask;
    uint32_t sampler_edits;
    uint32_t source[8];
    uint32_t table_offset[8];
    uint32_t ptr_offset[8];
    uint32_t immediate[8];
    uint32_t constant_root;
    uint32_t apply_scene_mip_bias;
} BineReadyDescriptorBinding;
BINE_STATIC_ASSERT(sizeof(BineReadyDescriptorBinding) == 160u,
                   "BineReadyDescriptorBinding must be 160 bytes");

typedef struct BineReadyResourceSlot {
    BineReadyDescriptorBinding binding;
    uint32_t plan_slot;
    uint32_t ordinal;
    uint32_t expected_spec_key;
    uint8_t bindless_kind;
    uint8_t is_depth;
    uint16_t reserved0;
} BineReadyResourceSlot;
BINE_STATIC_ASSERT(sizeof(BineReadyResourceSlot) == 176u,
                   "BineReadyResourceSlot must be 176 bytes");

typedef struct BineReadyIndexBlock {
    uint32_t image[8];
    uint32_t sampler[8];
    uint32_t epoch;
    uint32_t valid;
    uint64_t generation;
    uint32_t gate_built;
    uint32_t reserved0;
} BineReadyIndexBlock;
BINE_STATIC_ASSERT(sizeof(BineReadyIndexBlock) == 88u, "BineReadyIndexBlock must be 88 bytes");

typedef struct BineReadyRegisterResult {
    uint64_t required_seq;
    uint64_t image_gen;
    uint32_t image_tag;
    uint16_t table_slot;
    uint8_t status; /* 0=Missing, 1=Pending, 2=PublishedEligible, 3=ContextUnavailable */
    uint8_t reserved0;
} BineReadyRegisterResult;
BINE_STATIC_ASSERT(sizeof(BineReadyRegisterResult) == 24u,
                   "BineReadyRegisterResult must be 24 bytes");

typedef struct BineReadyUntrappedEntry {
    uint64_t table_addr;
    uint64_t chunk_addr;
    uint64_t pgm_hash;
    uint32_t pgm_addr;
    uint32_t sw_stage;
    uint32_t ud_source;
    uint8_t from_lib;
    uint8_t in_buffer;
    uint8_t reserved0[2];
} BineReadyUntrappedEntry;
BINE_STATIC_ASSERT(sizeof(BineReadyUntrappedEntry) == 40u,
                   "BineReadyUntrappedEntry must be 40 bytes");

typedef struct BineReadyTrapSummary {
    uint64_t armed;
    uint64_t already;
    uint64_t skipped;
    uint64_t faults;
    uint64_t announced;
    uint64_t lifts;
    uint64_t waits;
    uint64_t wait_skips;
    uint64_t wait_cycles;
    uint64_t lift_cycles;
    uint64_t arm_cycles;
} BineReadyTrapSummary;
BINE_STATIC_ASSERT(sizeof(BineReadyTrapSummary) == 88u, "BineReadyTrapSummary must be 88 bytes");

typedef uint32_t (*BineReadyU32Fn)(void);
typedef uint64_t (*BineReadyU64Fn)(void);
typedef int32_t (*BineReadyU64BoolFn)(uint64_t v);
typedef int32_t (*BineReadyRangeBoolFn)(uint64_t addr, uint64_t size);
typedef void (*BineReadyCeDumpFn)(uint64_t addr, const void *src, uint32_t size);
typedef void (*BineReadyImageKeyFn)(const char *where, uint64_t pgm_hash, uint32_t sw_stage,
                                    uint32_t plan_slot, const uint32_t *tsharp8,
                                    uint32_t spec_key, int32_t status);
typedef void (*BineReadySamplerKeyFn)(const char *where, uint64_t pgm_hash, uint32_t sw_stage,
                                      uint32_t plan_slot, const uint32_t *ssharp4,
                                      uint32_t spec_key, int32_t status);
typedef void (*BineReadyPreRegImgFn)(const uint32_t *tsharp8, uint32_t spec_key,
                                     BineReadyRegisterResult *out_res);
typedef void (*BineReadyPreRegSmpFn)(const uint32_t *ssharp4, uint32_t spec_key,
                                     BineReadyRegisterResult *out_res);
typedef int32_t (*BineReadyLookupImgFn)(const uint32_t *tsharp8, uint32_t spec_key, uint32_t epoch,
                                        uint32_t *out_index);
typedef int32_t (*BineReadyLookupSmpFn)(const uint32_t *ssharp4, uint32_t spec_key, uint32_t epoch,
                                        uint32_t *out_index);
typedef int32_t (*BineReadyMatchImgFn)(const uint32_t *tsharp8, uint16_t usage, int32_t force_degamma,
                                       uint32_t *out_spec_key, uint8_t *out_bindless_kind,
                                       int32_t *out_is_null, char *reason_buf, uint32_t reason_cap);
typedef int32_t (*BineReadyMatchSmpFn)(const uint32_t *ssharp4, uint16_t usage,
                                       uint32_t sampler_edits, uint32_t *out_spec_key,
                                       int32_t *out_is_null, int32_t apply_scene_mip_bias);
typedef int32_t (*BineReadyResolveTableFn)(const BineReadyDescriptorBinding *binding,
                                           const uint32_t *flat, uint32_t flat_count,
                                           uint32_t *out_dwords8);
typedef void (*BineReadyTrapSummaryFn)(BineReadyTrapSummary *out_summary);
typedef void (*BineReadyCensusNoteImgFn)(uint64_t addr, uint64_t size, const char *what);
typedef void (*BineReadyCensusNoteCandFn)(uint64_t pgm_hash, uint32_t sw_stage, uint64_t stage_state);
typedef void (*BineReadyCensusNoteHdrFn)(uint64_t vs_pgm, uint64_t ps_pgm);
typedef int32_t (*BineReadyStageMaskFn)(uint16_t mask, const uint32_t *ud, uint32_t ud_count,
                                        const uint32_t *root_read_bytes, uint32_t root_bytes_count);
typedef uint32_t (*BineShaderStageU32Fn)(uint32_t sw_stage);
typedef int32_t (*BineReadyStageCheckFn)(const void *graphics_pipeline_or_stage, uint32_t stage);
typedef uint64_t (*BineGplHashSpecFn)(const uint32_t *spec56);
typedef int32_t (*BineGplSupportedFn)(const void *gpl_manager);
typedef int32_t (*BineGplPreRasterFn)(void *gpl_manager, uint64_t device_handle,
                                      uint64_t ready_layout_handle, uint64_t pipeline_cache_handle,
                                      uint64_t vs_hash, uint32_t subgroup_size,
                                      const uint32_t *spirv_words, uint64_t word_count);
typedef int32_t (*BineGplFragmentFn)(void *gpl_manager, uint64_t device_handle,
                                     uint64_t ready_layout_handle, uint64_t pipeline_cache_handle,
                                     uint64_t fs_hash, uint64_t stage_state_hash,
                                     uint32_t subgroup_size, int32_t sample_shading_enable,
                                     const uint32_t *spec56_or_null,
                                     const uint32_t *spirv_words, uint64_t word_count);
typedef int32_t (*BineSpirvCachePathFn)(char *out_buf, uint32_t cap);
typedef int32_t (*BineSpirvCacheValidFn)(const char *path, uint32_t v2_module_version,
                                          uint64_t translator_hash, uint64_t ready_flags,
                                          uint64_t game_scan_fingerprint);
typedef void (*BineSpirvCacheEntrySinkFn)(void *ctx, uint8_t stage, int32_t sample_shading_enable,
                                          int32_t has_spec_constants, uint64_t pgm_hash,
                                          uint64_t stage_state_hash, uint32_t subgroup_size,
                                          const uint32_t *spec56, const uint32_t *spirv,
                                          uint64_t spirv_words);
typedef int32_t (*BineSpirvCacheLoadFn)(const char *path, uint32_t v2_module_version,
                                         uint64_t translator_hash, uint64_t ready_flags,
                                         uint64_t game_scan_fingerprint,
                                         BineSpirvCacheEntrySinkFn sink, void *ctx);
typedef int32_t (*BineSpirvCacheSaveFn)(const char *path, uint32_t v2_module_version,
                                         uint64_t translator_hash, uint64_t ready_flags,
                                         uint64_t game_scan_fingerprint, uint64_t entry_count,
                                         int32_t (*read_entry)(void *ctx, uint64_t idx,
                                                               uint8_t *out_stage,
                                                               int32_t *out_sample_shading,
                                                               int32_t *out_has_spec,
                                                               uint64_t *out_pgm_hash,
                                                               uint64_t *out_state_hash,
                                                               uint32_t *out_subgroup,
                                                               uint32_t *out_spec56,
                                                               const uint32_t **out_spirv,
                                                               uint64_t *out_words),
                                         void *ctx);

/* stage_flags: bit 0 is needs_buffer_offsets, bits 1..11 are the canonical
 * SPIR-V float-mode flags in the GPLS cache order. Legacy callers pass 0 or 1. */
typedef uint64_t (*BineReadyStageStateHashFn)(uint64_t base_stage_hash, uint64_t pgm_hash,
                                             uint32_t sw_stage, uint32_t subgroup_size,
                                             uint32_t page_shift, int32_t allow_images,
                                             int32_t verify, int32_t scene_mip_bias,
                                             int32_t multistage, int32_t flat_only,
                                             int32_t stage_flags);
typedef const uint32_t *(*BineSpirvLookupFn)(void *ctx, uint8_t stage, uint64_t pgm_hash,
                                             uint64_t stage_state_hash, uint32_t subgroup_size,
                                             uint64_t *out_word_count);
typedef uint64_t (*BineGplPrecompilePipelinesFn)(
    void *gpl_manager, uint64_t device_handle, uint64_t layout_handle, uint64_t cache_handle,
    uint32_t v2_module_version, uint64_t translator_hash, uint64_t ready_flags,
    uint64_t game_scan_fingerprint, uint32_t num_threads, const volatile int32_t *stop_flag,
    BineSpirvLookupFn spirv_lookup, void *spirv_ctx, uint64_t *out_loaded,
    uint64_t *out_skipped);

typedef struct BineReadyOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineCoherenceBoolFn, ready_wanted);
    BINE_PTR_FIELD(BineCoherenceBoolFn, ready_images_wanted);
    BINE_PTR_FIELD(BineCoherenceBoolFn, ready_geom_tess_wanted);
    BINE_PTR_FIELD(BineCoherenceBoolFn, index_on_workers_wanted);
    BINE_PTR_FIELD(BineCoherenceBoolFn, non_ready_admit_wanted);
    BINE_PTR_FIELD(BineCoherenceBoolFn, context_unavailable);
    BINE_PTR_FIELD(BineCoherenceBoolFn, has_table_flush_work);
    BINE_PTR_FIELD(BineCoherenceBoolFn, scene_mip_bias_active);
    BINE_PTR_FIELD(BineCoherenceBoolFn, has_pipeline_layout);
    BINE_PTR_FIELD(BineReadyU32Fn, current_epoch);
    BINE_PTR_FIELD(BineReadyU32Fn, published_epoch);
    BINE_PTR_FIELD(BineReadyU64Fn, invalidation_epoch);
    BINE_PTR_FIELD(BineReadyU64Fn, registration_seq);
    BINE_PTR_FIELD(BineReadyU64Fn, published_seq);
    BINE_PTR_FIELD(BineReadyU64Fn, index_generation);
    BINE_PTR_FIELD(BineReadyU64BoolFn, is_published_seq_covered);
    BINE_PTR_FIELD(BineReadyPreRegImgFn, pre_register_image_slot);
    BINE_PTR_FIELD(BineReadyPreRegSmpFn, pre_register_sampler_slot);
    BINE_PTR_FIELD(BineReadyLookupImgFn, lookup_image_index);
    BINE_PTR_FIELD(BineReadyLookupSmpFn, lookup_sampler_index);
    BINE_PTR_FIELD(BineReadyMatchImgFn, match_ready_image_slot);
    BINE_PTR_FIELD(BineReadyMatchSmpFn, match_ready_sampler_slot);
    BINE_PTR_FIELD(BineReadyResolveTableFn, resolve_bind_table_binding);
    BINE_PTR_FIELD(BineReadyStageMaskFn, stage_touches_ce);
    BINE_PTR_FIELD(BineReadyStageMaskFn, stage_roots_backed);
    BINE_PTR_FIELD(BineReadyCeDumpFn, note_ce_dump);
    BINE_PTR_FIELD(BineReadyRangeBoolFn, touches_ce_range);
    BINE_PTR_FIELD(BineReadyImageKeyFn, trace_image_key);
    BINE_PTR_FIELD(BineReadySamplerKeyFn, trace_sampler_key);
    BINE_PTR_FIELD(BineCoherenceBoolFn, traps_enabled);
    BINE_PTR_FIELD(BineCoherenceRangeVoidFn, traps_arm);
    BINE_PTR_FIELD(BineReadyTrapSummaryFn, traps_get_summary);
    BINE_PTR_FIELD(BineCoherenceVoidFn, traps_report);
    BINE_PTR_FIELD(BineCoherenceBoolFn, census_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, census_untrapped_entry);
    BINE_PTR_FIELD(BineReadyCensusNoteImgFn, census_note_untrapped);
    BINE_PTR_FIELD(BineReadyCensusNoteCandFn, census_note_no_candidate);
    BINE_PTR_FIELD(BineReadyCensusNoteHdrFn, census_note_no_stage_header);
    BINE_PTR_FIELD(BineCoherenceVoidFn, census_report);
    BINE_PTR_FIELD(BineReadyCeDumpFn, ce_ring_record_dump);
    BINE_PTR_FIELD(BineReadyU32Fn, v2_module_version);
    BINE_PTR_FIELD(BineReadyU64Fn, v2_translator_hash);
    BINE_PTR_FIELD(BineShaderStageU32Fn, user_data_binding_for_stage);
    BINE_PTR_FIELD(BineGplHashSpecFn, gpl_hash_color_spec);
    BINE_PTR_FIELD(BineGplSupportedFn, gpl_is_supported);
    BINE_PTR_FIELD(BineGplPreRasterFn, gpl_create_pre_raster);
    BINE_PTR_FIELD(BineGplFragmentFn, gpl_create_fragment);
    BINE_PTR_FIELD(BineSpirvCachePathFn, spirv_cache_default_path);
    BINE_PTR_FIELD(BineSpirvCacheValidFn, spirv_cache_is_header_valid);
    BINE_PTR_FIELD(BineSpirvCacheLoadFn, spirv_cache_load);
    BINE_PTR_FIELD(BineSpirvCacheSaveFn, spirv_cache_save);
    BINE_PTR_FIELD(BineReadyStageStateHashFn, ready_stage_state_hash);
    BINE_PTR_FIELD(BineGplPrecompilePipelinesFn, gpl_precompile_pipelines);
    BINE_PTR_FIELD(void *, user_data);
} BineReadyOps;
BINE_STATIC_ASSERT(sizeof(BineReadyOps) == 440u, "BineReadyOps must be 440 bytes");

/* GameVkDirect host ops (span recording/execution + libGnm direct hooks). */
typedef struct BineGvdRegDelta {
    uint32_t word;
    uint32_t value;
} BineGvdRegDelta;
BINE_STATIC_ASSERT(sizeof(BineGvdRegDelta) == 8u, "BineGvdRegDelta must be 8 bytes");

typedef struct BineGvdSpanInfo {
    uint32_t dwords;
    uint32_t draws;
    uint32_t has_target_hint_reg;
    uint32_t has_index_base;
    uint64_t final_index_base;
    uint32_t has_index_type;
    uint32_t final_index_type;
    uint32_t has_num_instances;
    uint32_t final_num_instances;
    uint32_t delta_count;
    uint32_t preamble_delta_count;
    BINE_PTR_FIELD(const BineGvdRegDelta *, deltas);
    BINE_PTR_FIELD(const BineGvdRegDelta *, preamble_deltas);
} BineGvdSpanInfo;
BINE_STATIC_ASSERT(sizeof(BineGvdSpanInfo) == 64u, "BineGvdSpanInfo must be 64 bytes");

typedef int32_t (*BineGvdSubmitGfxFn)(uint64_t dcb_addr, const uint32_t *dcb_words, uint32_t dcb_dwords,
                                      uint64_t submit_stamp, void **out_direct_spans);
typedef void *(*BineGvdTryTakeSpanFn)(uint64_t start_addr, const uint32_t *packets,
                                      uint32_t max_dwords, uint64_t submit_stamp,
                                      BineGvdSpanInfo *out_info);
typedef void *(*BineGvdTryTakeSubmitSpanFn)(void *span_list, uint32_t *next_idx, uint32_t cur_off,
                                            const uint32_t *packets, uint32_t max_dwords,
                                            BineGvdSpanInfo *out_info);
typedef uint32_t (*BineGvdFastPacketsStopOffFn)(void *span_list, uint32_t *next_idx, uint32_t cur_off,
                                                uint32_t max_dwords);
typedef void (*BineGvdReleaseSpanListFn)(void *span_list);
typedef int32_t (*BineGvdTryExecSpanFn)(void *rast, void *cp, uint32_t *regs, uint32_t reg_count,
                                        void *span, BineGvdSpanInfo *out_info);
typedef void (*BineGvdReleaseSpanFn)(void *span);
typedef void (*BineGvdVerifyArmFn)(const void *span, const uint32_t *end_ptr);
typedef void (*BineGvdVerifyCheckFn)(const uint32_t *at_ptr, const uint32_t *regs, uint32_t reg_count);
typedef void (*BineGvdObserveDcbRangeFn)(uint64_t dcb_ptr, uint64_t beginptr, uint64_t endptr, uint64_t cmdptr);
typedef void (*BineGvdObserveDcbDrawFn)(uint64_t dcb_ptr, uint32_t method, uint64_t beginptr,
                                         uint64_t endptr, uint64_t cmdptr, uint64_t index_addr,
                                         uint32_t index_count, uint32_t index_size);
typedef void (*BineGvdAddrFn)(const uint32_t *cmdptr);
typedef void (*BineGvdU32Fn)(uint32_t dwords);
typedef int32_t (*BineGvdShadowDrawFn)(uint64_t guest_draw_addr, uint64_t stamp,
                                        uint64_t packet_addr, const uint32_t *regs, uint32_t reg_count);
typedef void (*BineGvdShadowSubmitFn)(uint64_t dcb_addr, uint64_t stamp);
typedef void (*BineGvdImportedDrawFn)(const uint32_t *cmdbuf, uint32_t op, uint32_t index_count,
                                       uint64_t index_arg, uint32_t flags);
typedef int32_t (*BineGvdCheckRangeFn)(uint64_t dst, uint64_t src, uint32_t num_bytes);
typedef int32_t (*BineGvdEventFn)(uint32_t event_type);
typedef void *(*BineGvdProfBeginFn)(uint32_t zone_id);
typedef void (*BineGvdProfEndFn)(void *scope_token);
typedef void (*BineGvdProfSampleFn)(uint32_t bucket, uint64_t ns);
typedef void (*BineGvdHookSetRegFn)(uint64_t cmdbuf, uint32_t packet_bytes, uint32_t reg_word,
                                     uint32_t value, uint32_t hook_id);
typedef void (*BineGvdHookSetRegPairFn)(uint64_t cmdbuf, uint32_t packet_bytes, uint32_t reg_word,
                                         uint32_t v0, uint32_t v1, uint32_t hook_id);
typedef void (*BineGvdHookSetUdFn)(uint64_t cmdbuf, uint32_t packet_bytes, uint32_t stage,
                                    uint32_t start_slot, uint32_t count, const uint32_t *values,
                                    uint32_t hook_id);
typedef void (*BineGvdHookSetPtrUdFn)(uint64_t cmdbuf, uint32_t stage, uint32_t start_slot,
                                       uint64_t ptr_val);
typedef void (*BineGvdHookShaderFn)(uint64_t cmdbuf, const uint32_t *regs, uint32_t modifier,
                                    int32_t is_update);
typedef void (*BineGvdHookPsFn)(uint64_t cmdbuf, const uint32_t *regs, int32_t is_update,
                                int32_t sdk350, uint32_t modifier);
typedef void (*BineGvdHookRtFn)(uint64_t cmdbuf, uint32_t slot, const uint32_t *rt_regs,
                                uint32_t sdk_ver);
typedef void (*BineGvdHookDrtFn)(uint64_t cmdbuf, const uint32_t *drt_regs);
typedef void (*BineGvdHookU32Fn)(uint64_t cmdbuf, uint32_t val);
typedef void (*BineGvdHookU64Fn)(uint64_t cmdbuf, uint64_t val);
typedef void (*BineGvdHookBlendFn)(uint64_t cmdbuf, uint32_t r, uint32_t g, uint32_t b, uint32_t a);
typedef void (*BineGvdHookVpFn)(uint64_t cmdbuf, uint32_t id, uint32_t dmin, uint32_t dmax,
                                const uint32_t *scale3, const uint32_t *offset3);
typedef void (*BineGvdHookAllocFn)(uint64_t cmdbuf, uint32_t size, uint32_t align);
typedef void (*BineGvdHookAdvFn)(uint64_t cmdbuf, uint32_t bytes, uint32_t hook_id);

typedef struct BineGameVkDirectOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const volatile int32_t *, enabled_ptr);
    BINE_PTR_FIELD(const volatile int32_t *, hook_direct_enabled_ptr);
    BINE_PTR_FIELD(BineCoherenceBoolFn, enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, verify_mode);
    BINE_PTR_FIELD(BineCoherenceBoolFn, report_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, on_demand_admit_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, hook_direct_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, hook_direct_on);
    BINE_PTR_FIELD(BineCoherenceBoolFn, occlusion_batch_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, shadow_skip_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, idle_flush_enabled);
    BINE_PTR_FIELD(BineCoherenceBoolFn, range_skip_enabled);
    BINE_PTR_FIELD(BineGvdSubmitGfxFn, on_submit_gfx);
    BINE_PTR_FIELD(BineGvdTryTakeSpanFn, try_take_span);
    BINE_PTR_FIELD(BineGvdTryTakeSubmitSpanFn, try_take_submit_span);
    BINE_PTR_FIELD(BineGvdFastPacketsStopOffFn, fast_packets_stop_off);
    BINE_PTR_FIELD(BineGvdReleaseSpanListFn, release_span_list);
    BINE_PTR_FIELD(BineGvdTryExecSpanFn, try_execute_span);
    BINE_PTR_FIELD(BineGvdReleaseSpanFn, release_unused_span);
    BINE_PTR_FIELD(BineGvdVerifyArmFn, verify_arm);
    BINE_PTR_FIELD(BineGvdVerifyCheckFn, verify_check);
    BINE_PTR_FIELD(BineCoherenceBoolFn, verify_armed);
    BINE_PTR_FIELD(BineGvdObserveDcbRangeFn, observe_dcb_range);
    BINE_PTR_FIELD(BineGvdObserveDcbDrawFn, observe_dcb_draw);
    BINE_PTR_FIELD(BineGvdAddrFn, observe_run_anchor);
    BINE_PTR_FIELD(BineGvdAddrFn, close_addr_span);
    BINE_PTR_FIELD(BineGvdHookAdvFn, close_dcb_span);
    BINE_PTR_FIELD(BineGvdU32Fn, note_dcb_dwords_fast_packets);
    BINE_PTR_FIELD(BineGvdU32Fn, note_dcb_dwords_non_draw);
    BINE_PTR_FIELD(BineGvdU32Fn, note_dcb_dwords_skipped);
    BINE_PTR_FIELD(BineCoherenceVoidFn, submit_coverage);
    BINE_PTR_FIELD(BineGvdShadowSubmitFn, note_shadow_submit);
    BINE_PTR_FIELD(BineGvdShadowDrawFn, consume_recorded_draw_for_shadow);
    BINE_PTR_FIELD(BineGvdImportedDrawFn, observe_imported_draw);
    BINE_PTR_FIELD(BineGvdCheckRangeFn, is_no_op_dma_data);
    BINE_PTR_FIELD(BineGvdEventFn, is_non_occlusion_event_write);
    BINE_PTR_FIELD(BineGvdHookSetRegFn, observe_hook_set_reg);
    BINE_PTR_FIELD(BineGvdHookSetRegPairFn, observe_hook_set_reg_pair);
    BINE_PTR_FIELD(BineGvdHookSetUdFn, observe_hook_set_user_data);
    BINE_PTR_FIELD(BineGvdHookSetPtrUdFn, observe_hook_set_pointer_in_user_data);
    BINE_PTR_FIELD(BineGvdHookShaderFn, observe_hook_set_vs_shader);
    BINE_PTR_FIELD(BineGvdHookPsFn, observe_hook_set_ps_shader);
    BINE_PTR_FIELD(BineGvdHookShaderFn, observe_hook_set_es_shader);
    BINE_PTR_FIELD(BineGvdHookShaderFn, observe_hook_set_hs_shader);
    BINE_PTR_FIELD(BineGvdHookShaderFn, observe_hook_set_ls_shader);
    BINE_PTR_FIELD(BineGvdHookRtFn, observe_hook_set_render_target);
    BINE_PTR_FIELD(BineGvdHookDrtFn, observe_hook_set_depth_render_target);
    BINE_PTR_FIELD(BineGvdHookU64Fn, observe_hook_set_index_buffer);
    BINE_PTR_FIELD(BineGvdHookU32Fn, observe_hook_set_index_size);
    BINE_PTR_FIELD(BineGvdHookBlendFn, observe_hook_set_blend_color);
    BINE_PTR_FIELD(BineGvdHookVpFn, observe_hook_set_viewport);
    BINE_PTR_FIELD(BineGvdHookU32Fn, observe_hook_set_num_instances);
    BINE_PTR_FIELD(BineGvdHookU32Fn, observe_hook_set_predication);
    BINE_PTR_FIELD(BineGvdHookAllocFn, observe_hook_allocate);
    BINE_PTR_FIELD(BineGvdHookAdvFn, observe_hook_advance_raw);
    BINE_PTR_FIELD(BineCoherenceBoolFn, profile_enabled);
    BINE_PTR_FIELD(BineGvdProfSampleFn, note_prof_sample);
    BINE_PTR_FIELD(void *, user_data);
} BineGameVkDirectOps;
BINE_STATIC_ASSERT(sizeof(BineGameVkDirectOps) == 472u, "BineGameVkDirectOps must be 472 bytes");

/* VideoOut attribute descriptor passed into Presenter across C99 ABI. */
typedef struct BineVoBufferGroup {
    uint32_t is_occupied;
    uint32_t pixel_format;
    int32_t tiling_mode;
    int32_t aspect_ratio;
    uint32_t width;
    uint32_t height;
    uint32_t pitch_in_pixel;
    uint32_t option;
} BineVoBufferGroup;
BINE_STATIC_ASSERT(sizeof(BineVoBufferGroup) == 32u, "BineVoBufferGroup must be 32 bytes");

typedef void (*BineRastInOrderTaskFn)(void *rasterizer, const uint8_t *data);
typedef void (*BineRastSignalCallbackFn)(void *ctx);
typedef void (*BineRastDrawFn)(void *rast, int32_t is_indexed, uint32_t index_offset,
                               void *prepared, uint64_t guest_draw_addr, uint64_t submit_stamp,
                               const uint32_t *regs, uint32_t reg_count);
typedef void (*BineRastDrawIndFn)(void *rast, int32_t is_indexed, uint64_t arg_address,
                                  uint32_t offset, uint32_t stride, uint32_t max_count,
                                  uint64_t count_address, uint16_t vtx_sgpr, uint16_t inst_sgpr,
                                  uint64_t guest_draw_addr, uint64_t submit_stamp);
typedef void (*BineRastDispatchFn)(void *rast, const uint32_t *cs_regs, uint32_t cs_dwords);
typedef void (*BineRastDispatchIndFn)(void *rast, uint64_t address, uint32_t offset, uint32_t size,
                                      const uint32_t *cs_regs, uint32_t cs_dwords);
typedef int32_t (*BineRastRunInOrderFn)(void *rast, BineRastInOrderTaskFn task, const void *data,
                                        uint64_t size, uint64_t toggle_bit, int32_t is_draw);
typedef void (*BineRastSignalAfterGpuFn)(void *rast, BineRastSignalCallbackFn fn, void *ctx,
                                         void (*destroy)(void *ctx), uint64_t write_addr,
                                         uint64_t write_val, uint32_t write_bytes);
typedef void (*BineRastVoidFn)(void *rast);
typedef void (*BineRastU32Fn)(void *rast, uint32_t arg);
typedef void (*BineRastU64Fn)(void *rast, uint64_t arg);
typedef void (*BineRastRangesFn)(void *rast, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
typedef int32_t (*BineRastBoolFn)(void *rast);
typedef uint64_t (*BineRastRetU64Fn)(void *rast);
typedef int32_t (*BineRastDrawPipeReachedFn)(void *rast, uint64_t pos);
typedef int32_t (*BineRastPendingSigValFn)(void *rast, uint64_t addr, uint64_t *out_val);
typedef void (*BineRastFillBufFn)(void *rast, uint64_t addr, uint32_t bytes, uint32_t val,
                                  int32_t is_gds, int32_t wait_ready);
typedef void (*BineRastCopyBufFn)(void *rast, uint64_t dst, uint64_t src, uint32_t bytes,
                                  int32_t dst_gds, int32_t src_gds);
typedef int32_t (*BineRastWriteGpuFn)(void *rast, uint64_t addr, uint64_t val, uint32_t bytes);
typedef int32_t (*BineRastWriteDataGpuFn)(void *rast, uint64_t addr, const void *data, uint64_t size);
typedef int32_t (*BineRastTsGpuFn)(void *rast, uint64_t addr, int32_t is_64);
typedef void (*BineRastNoteWriteFn)(void *rast, uint64_t addr, const void *data, uint64_t size);
typedef void (*BineRastNoteRangeFn)(void *rast, uint64_t addr, uint64_t size);
typedef int32_t (*BineRastDmaWriteCpuFn)(void *rast, uint64_t dst, uint32_t bytes);
typedef int32_t (*BineRastDmaCopyCpuFn)(void *rast, uint64_t dst, uint64_t src, uint32_t bytes);
typedef void (*BineRastReadMemFn)(void *rast, void *dst, uint64_t src, uint64_t size);
typedef void (*BineRastMarkerBeginFn)(void *rast, const char *str, int32_t from_guest);
typedef void (*BineRastMarkerEndFn)(void *rast, int32_t from_guest);
typedef void (*BineRastMarkerColorFn)(void *rast, const char *str, uint32_t color, int32_t from_guest);
typedef int32_t (*BineRastOccEventFn)(void *rast, uint64_t addr, uint32_t pairs);
typedef int32_t (*BineRastOccCheckFn)(void *rast, const uint32_t *words, uint32_t count);
typedef int32_t (*BineRastEnqOccFn)(void *rast, uint64_t addr, uint32_t pairs);
typedef void (*BineRastDescSignalsFn)(void *rast, char *out_buf, uint32_t out_cap);
typedef void *(*BineDrawPrepNextFn)(void *rast);
typedef void (*BineDrawPrepBeginFn)(void *rast, uint64_t seq, const uint32_t *regs, uint32_t reg_count,
                                    uint64_t checksum);
typedef void *(*BineDrawPrepBuildFn)(void *rast, const uint32_t *words, uint32_t dwords);
typedef void (*BineDrawPrepEnqueueFn)(void *rast, uint64_t seq, void *submission);
typedef void (*BinePresenterCreateFn)(void *cp_opaque);
typedef void (*BinePresenterRegVoFn)(const BineVoBufferGroup *group, uint64_t cpu_addr);
typedef void *(*BinePresenterPrepBlankFn)(int32_t clear_to_black);
typedef void *(*BinePresenterPrepFrameFn)(const BineVoBufferGroup *group, uint64_t cpu_addr);
typedef void (*BinePresenterPresentFn)(void *frame, int32_t is_eop, int32_t record_frame);
typedef void (*BinePresenterWaitFn)(void *frame);
typedef void (*BinePresenterSetHDRFn)(int32_t enable);
typedef void (*BinePresenterSetGammaFn)(float gamma);
typedef void (*BineStrFn)(const char *str);

typedef struct BineRenderHostOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BinePresenterCreateFn, presenter_create);
    BINE_PTR_FIELD(BineCoherenceVoidFn, presenter_destroy);
    BINE_PTR_FIELD(BineCoherenceBoolFn, presenter_is_hdr_supported);
    BINE_PTR_FIELD(BinePresenterSetHDRFn, presenter_set_hdr);
    BINE_PTR_FIELD(BinePresenterSetGammaFn, presenter_set_gamma);
    BINE_PTR_FIELD(BinePresenterRegVoFn, presenter_register_vo_surface);
    BINE_PTR_FIELD(BinePresenterPrepBlankFn, presenter_prepare_blank_frame);
    BINE_PTR_FIELD(BinePresenterPrepFrameFn, presenter_prepare_frame);
    BINE_PTR_FIELD(BinePresenterPresentFn, presenter_present);
    BINE_PTR_FIELD(BinePresenterWaitFn, presenter_wait_rendered);
    BINE_PTR_FIELD(BineRastDrawFn, rasterizer_draw);
    BINE_PTR_FIELD(BineRastDrawIndFn, rasterizer_draw_indirect);
    BINE_PTR_FIELD(BineRastDispatchFn, rasterizer_dispatch_direct);
    BINE_PTR_FIELD(BineRastDispatchIndFn, rasterizer_dispatch_indirect);
    BINE_PTR_FIELD(BineRastU32Fn, rasterizer_drain_draw_pipe);
    BINE_PTR_FIELD(BineRastRunInOrderFn, rasterizer_run_in_order);
    BINE_PTR_FIELD(BineRastSignalAfterGpuFn, rasterizer_signal_after_gpu);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_flush);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_finish);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_on_submit);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_submit_for_signals);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_request_signal_flush);
    BINE_PTR_FIELD(BineRastBoolFn, rasterizer_pipe_signals);
    BINE_PTR_FIELD(BineRastBoolFn, rasterizer_has_unsubmitted_signals);
    BINE_PTR_FIELD(BineRastBoolFn, rasterizer_draw_pipe_idle);
    BINE_PTR_FIELD(BineRastRetU64Fn, rasterizer_draw_pipe_head);
    BINE_PTR_FIELD(BineRastDrawPipeReachedFn, rasterizer_draw_pipe_reached);
    BINE_PTR_FIELD(BineRastDescSignalsFn, rasterizer_describe_signals);
    BINE_PTR_FIELD(BineRastPendingSigValFn, rasterizer_pending_signal_value);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_new_guest_work_in_order);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_publish_ready_submission_in_order);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_process_dead_images_in_order);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_process_download_images);
    BINE_PTR_FIELD(BineRastU64Fn, rasterizer_note_frame_end_task);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_retire_submission);
    BINE_PTR_FIELD(BineRastRetU64Fn, rasterizer_post_queued);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_flush_post_thread);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_wait_previous_frame);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_stream_submit_at_boundary);
    BINE_PTR_FIELD(BineRastU32Fn, rasterizer_flush_pending_game_vk_spans);
    BINE_PTR_FIELD(BineRastBoolFn, rasterizer_has_pending_game_vk_spans);
    BINE_PTR_FIELD(BineRastFillBufFn, rasterizer_fill_buffer);
    BINE_PTR_FIELD(BineRastCopyBufFn, rasterizer_copy_buffer);
    BINE_PTR_FIELD(BineRastTsGpuFn, rasterizer_write_timestamp_on_gpu);
    BINE_PTR_FIELD(BineRastWriteGpuFn, rasterizer_write_label_on_gpu);
    BINE_PTR_FIELD(BineRastWriteDataGpuFn, rasterizer_write_data_on_gpu);
    BINE_PTR_FIELD(BineRastNoteWriteFn, rasterizer_note_command_write);
    BINE_PTR_FIELD(BineRastNoteWriteFn, rasterizer_note_command_write_in_order);
    BINE_PTR_FIELD(BineRastNoteWriteFn, rasterizer_note_late_command_write);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_note_pending_read);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_note_pending_gpu_write);
    BINE_PTR_FIELD(BineRastNoteWriteFn, rasterizer_note_const_ram_dump);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_note_copy_into_memory);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_note_ready_ce_dump);
    BINE_PTR_FIELD(BineRastU64Fn, rasterizer_note_stream_work);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_note_stream_write);
    BINE_PTR_FIELD(BineRastDmaWriteCpuFn, rasterizer_dma_may_write_on_cpu);
    BINE_PTR_FIELD(BineRastDmaCopyCpuFn, rasterizer_dma_may_copy_on_cpu);
    BINE_PTR_FIELD(BineRastReadMemFn, rasterizer_read_memory);
    BINE_PTR_FIELD(BineRastVoidFn, rasterizer_wait_host_copies);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_wait_host_copies_for);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_wait_for_pending_reads);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_wait_for_in_place_reads_of);
    BINE_PTR_FIELD(BineRastNoteRangeFn, rasterizer_wait_for_ready_reads_of);
    BINE_PTR_FIELD(BineRastRangesFn, rasterizer_set_direct_cb_ranges);
    BINE_PTR_FIELD(BineRastRetU64Fn, rasterizer_occlusion_events);
    BINE_PTR_FIELD(BineRastOccEventFn, rasterizer_occlusion_event);
    BINE_PTR_FIELD(BineRastOccCheckFn, rasterizer_can_batch_occlusion_event);
    BINE_PTR_FIELD(BineCoherenceBoolFn, rasterizer_occlusion_translated);
    BINE_PTR_FIELD(BineRastEnqOccFn, rasterizer_enqueue_pending_game_vk_occlusion);
    BINE_PTR_FIELD(BineRastBoolFn, rasterizer_host_markers_enabled);
    BINE_PTR_FIELD(BineRastMarkerBeginFn, rasterizer_scope_marker_begin);
    BINE_PTR_FIELD(BineRastMarkerEndFn, rasterizer_scope_marker_end);
    BINE_PTR_FIELD(BineRastMarkerColorFn, rasterizer_scoped_marker_insert_color);
    BINE_PTR_FIELD(BineRastBoolFn, draw_prep_enabled);
    BINE_PTR_FIELD(BineDrawPrepBeginFn, draw_prep_begin_submission);
    BINE_PTR_FIELD(BineDrawPrepNextFn, draw_prep_next_draw);
    BINE_PTR_FIELD(BineRastU64Fn, draw_prep_end_submission);
    BINE_PTR_FIELD(BineDrawPrepBuildFn, draw_prep_build);
    BINE_PTR_FIELD(BineDrawPrepEnqueueFn, draw_prep_enqueue);
    BINE_PTR_FIELD(BineRastRetU64Fn, rasterizer_current_tick);
    BINE_PTR_FIELD(BineRastDrawPipeReachedFn, rasterizer_signals_published);
    BINE_PTR_FIELD(BineCoherenceVoidFn, low_latency_game_frame_start);
    BINE_PTR_FIELD(BineCoherenceVoidFn, low_latency_game_frame_end);
    BINE_PTR_FIELD(BineRastU64Fn, frame_capture_add_display_buffer);
    BINE_PTR_FIELD(BineRastU64Fn, frame_capture_on_flip);
    BINE_PTR_FIELD(BineStrFn, submit_sync_report);
    BINE_PTR_FIELD(BineCoherenceVoidFn, breadcrumbs_report_unfinished);
    BINE_PTR_FIELD(BineCoherenceBoolFn, guest_memory_host_imported);
    BINE_PTR_FIELD(BineCoherenceBoolFn, guest_memory_lazy);
    BINE_PTR_FIELD(BineCoherenceBoolFn, draw_pipe_in_pass_worker);
    BINE_PTR_FIELD(void *, user_data);
} BineRenderHostOps;
BINE_STATIC_ASSERT(sizeof(BineRenderHostOps) == 744u, "BineRenderHostOps must be 744 bytes");

typedef void (*BineReadyShadowStageBFn)(uint64_t packet, uint64_t stamp, uint32_t ready_refusal);
typedef struct BineReadyShadowOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineCoherenceBoolFn, enabled);
    BINE_PTR_FIELD(BineReadyShadowStageBFn, note_stage_b_draw);
    BINE_PTR_FIELD(BineCoherenceVoidFn, report);
    BINE_PTR_FIELD(void *, user_data);
} BineReadyShadowOps;
BINE_STATIC_ASSERT(sizeof(BineReadyShadowOps) == 40u, "BineReadyShadowOps must be 40 bytes");
typedef int (*BineCoreRegisterReadyShadowFn)(const BineReadyShadowOps *ops);

/* Runtime <-> libbbgpu host API replacing #include "gpu/bbgpu.h" in src/ and games/. */
#define BINE_GPU_HOST_ENTRY_SYMBOL "BineGetGpuHostApi"

typedef void (*BineNoteGpuWriteFn)(uint64_t address, uint64_t size, uint32_t tid, uint32_t source);
typedef void (*BineNoteMirrorCopyFn)(uint64_t address, uint64_t size);
typedef void (*BineApplyGameEffectsFn)(void);
typedef int32_t (*BineFrameRateLimitFn)(void);
typedef void (*BineFrameRateSetLimitFn)(int32_t fps);
typedef int32_t (*BineInstallGuestCodeHookFn)(uint64_t address, const uint8_t *expected_bytes,
                                             size_t expected_len, uint64_t tag, void *hook_fn,
                                             size_t skip_bytes);
typedef struct BineFrontendUiHooks {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineNoteGpuWriteFn, note_gpu_write);
    BINE_PTR_FIELD(BineNoteMirrorCopyFn, note_mirror_copy);
    BINE_PTR_FIELD(BineApplyGameEffectsFn, apply_game_effects);
    BINE_PTR_FIELD(BineFrameRateLimitFn, frame_rate_limit);
    BINE_PTR_FIELD(BineFrameRateSetLimitFn, frame_rate_set_limit);
    BINE_PTR_FIELD(BineInstallGuestCodeHookFn, install_guest_code_hook);
    BINE_PTR_FIELD(void *, user_data);
} BineFrontendUiHooks;
BINE_STATIC_ASSERT(sizeof(BineFrontendUiHooks) == 64u, "BineFrontendUiHooks must be 64 bytes");
typedef int (*BineCoreRegisterFrontendUiHooksFn)(const BineFrontendUiHooks *hooks);

typedef void (*BinePs4MemSetGrowFn)(const uint64_t *size_at, uint64_t initial);
typedef int32_t (*BinePs4MemDeferredFn)(uint64_t *phys, uint64_t *end);
typedef int32_t (*BinePs4MemPhysRangeFn)(uint64_t phys, uint64_t size);
typedef int32_t (*BinePs4ExtraDirectMapFn)(uint64_t size, uint64_t alignment, void **out);
typedef uint64_t (*BinePs4MemResolveFn)(const char *name);
typedef int32_t (*BinePs4SavedataSlotFn)(char *dir, size_t size);
typedef const char *(*BinePs4UserDirFn)(void);
typedef struct BinePs4RuntimeOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGuestRangeCallback, memory_note_write);
    BINE_PTR_FIELD(BineRtRewatchWriteNowFn, re_watch);
    BINE_PTR_FIELD(BinePs4ExtraDirectMapFn, extra_direct_map);
    BINE_PTR_FIELD(BinePs4MemSetGrowFn, memory_set_grow);
    BINE_PTR_FIELD(BinePs4MemDeferredFn, memory_deferred);
    BINE_PTR_FIELD(BinePs4MemPhysRangeFn, memory_commit);
    BINE_PTR_FIELD(BinePs4MemPhysRangeFn, memory_decommit);
    BINE_PTR_FIELD(BineGuestRangeCallback, memory_commit_ahead);
    BINE_PTR_FIELD(BinePs4MemResolveFn, memory_resolve);
    BINE_PTR_FIELD(BineRtHostPathFn, file_translate);
    BINE_PTR_FIELD(BinePs4UserDirFn, file_user_dir);
    BINE_PTR_FIELD(BinePs4SavedataSlotFn, savedata_active_slot);
    BINE_PTR_FIELD(void *, user_data);
} BinePs4RuntimeOps;
BINE_STATIC_ASSERT(sizeof(BinePs4RuntimeOps) == 112u, "BinePs4RuntimeOps must be 112 bytes");

typedef struct BineGpuImageRange {
    uint64_t address;
    uint64_t size;
} BineGpuImageRange;
BINE_STATIC_ASSERT(sizeof(BineGpuImageRange) == 16u, "BineGpuImageRange must be 16 bytes");

typedef struct BineGpuConfig {
    BINE_PTR_FIELD(const char *, title);
    BINE_PTR_FIELD(const char *, serial);
    BINE_PTR_FIELD(const char *, user_dir);
    uint32_t sdk_version;
    uint32_t psf_attributes;
    int32_t width;
    int32_t height;
} BineGpuConfig;
BINE_STATIC_ASSERT(sizeof(BineGpuConfig) == 40u, "BineGpuConfig must be 40 bytes");

enum {
    BINE_GPU_ENV_PUBLIC = 0,
    BINE_GPU_ENV_INTERNAL = 1,
    BINE_GPU_ENV_BUILD = 2
};

typedef int (*BineGpuEventFilterFn)(const void *sdl_event, void *sdl_window);
typedef void (*BineGpuPadFilterFn)(uint32_t *buttons, const uint8_t *sticks);
typedef int (*BineGpuPointerQueryFn)(void);
typedef int (*BineGpuInitFn)(const BineGpuConfig *config);
typedef void (*BineGpuRegKernelFn)(void);
typedef uintptr_t (*BineGpuResolveFn)(const char *scoped_nid);
typedef int (*BineGpuFaultFn)(void *ucontext, void *fault_address);
typedef int (*BineGpuSigillFn)(void *ucontext);
typedef uint32_t (*BineGpuSymCountFn)(void);
typedef void (*BineGpuGnmImportsFn)(const char *names, uint64_t stride, uint64_t count);
typedef void (*BineGpuPatchImgFn)(unsigned char *image, uint64_t size);
typedef void (*BineGpuPatchImgRangesFn)(unsigned char *image, uint64_t size,
                                        const BineGpuImageRange *ranges, uint64_t range_count,
                                        uint32_t sdk_version);
typedef void (*BineGpuPatchCodeFn)(unsigned char *code, uint64_t size);
typedef uint64_t (*BineGpuPatchF16cFn)(unsigned char *code, uint64_t size, uint64_t *installed,
                                        uint64_t *unhookable);
typedef int (*BineGpuVoidIntFn)(void);
typedef void (*BineGpuMouseTakeFn)(double *dx, double *dy, int *wheel_up, int *wheel_down);
typedef float (*BineGpuFloatFn)(void);
typedef uint64_t (*BineGpuU64Fn)(void);
typedef int (*BineGpuCamLookFn)(float yaw, float pitch);
typedef void (*BineGpuIntSetFn)(int enabled);
typedef int (*BineGpuTextBeginFn)(const char *initial, const char *prompt);
typedef int (*BineGpuTextPollFn)(char *out, uint64_t size);
typedef void (*BineGpuTrophySetupFn)(const char *sce_sys_host_dir, const char *user_dir);
typedef int (*BineGpuTrophyUnlockFn)(int id);
typedef void (*BineGpuOverlayBannerFn)(const char *text);
typedef void (*BineGpuAddEventFilterFn)(BineGpuEventFilterFn filter);
typedef void (*BineGpuAddPadFilterFn)(BineGpuPadFilterFn filter);
typedef void (*BineGpuAddPtrQueryFn)(BineGpuPointerQueryFn query);
typedef int (*BineGpuEnvKindFn)(const char *name, size_t name_len);
typedef void (*BineGpuDumpWritesFn)(void *ucontext);
typedef void (*BineGpuCohNoteWriteFn)(uint64_t addr, uint64_t size, int source);
typedef void (*BineGpuCohWriteFn)(uint64_t addr, uint64_t size, int source, uint64_t caller);
typedef void (*BineGpuVoidFn)(void);
typedef int (*BineGpuTool1Fn)(const char *a);
typedef int (*BineGpuTool2Fn)(const char *a, const char *b);
typedef int (*BineGpuTool3Fn)(const char *a, const char *b, const char *c);
typedef int (*BineGpuImportFn)(const char *cache_dir, const char *meta_path,
                               const char *recipes_path, uint64_t max_bytes, uint64_t max_shaders);
typedef int (*BineGpuMergeFn)(const char *a, const char *b, const char *c, const char *d,
                              const char *e, const char *f, int n);
typedef int (*BineGpuPredictFn)(const char *a, const char *b, const char *c, const char *d, int n);

typedef struct BineGpuHostApi {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineGpuInitFn, init);
    BINE_PTR_FIELD(BineGpuRegKernelFn, register_kernel);
    BINE_PTR_FIELD(BineGpuResolveFn, resolve);
    BINE_PTR_FIELD(BineGpuFaultFn, handle_fault);
    BINE_PTR_FIELD(BineGpuSigillFn, handle_illegal_instruction);
    BINE_PTR_FIELD(BineGpuSymCountFn, symbol_count);
    BINE_PTR_FIELD(BineGpuGnmImportsFn, gnm_imports);
    BINE_PTR_FIELD(BineGpuPatchImgFn, patch_image);
    BINE_PTR_FIELD(BineGpuPatchImgRangesFn, patch_image_ranges);
    BINE_PTR_FIELD(BineGpuPatchCodeFn, patch_sse4a);
    BINE_PTR_FIELD(BineGpuVoidFn, sse4a_report);
    BINE_PTR_FIELD(BineGpuPatchF16cFn, patch_f16c);
    BINE_PTR_FIELD(BineGpuVoidFn, f16c_report);
    BINE_PTR_FIELD(BineGpuVoidIntFn, overlay_captures_input);
    BINE_PTR_FIELD(BineGpuMouseTakeFn, mouse_take);
    BINE_PTR_FIELD(BineGpuVoidIntFn, mouse_captured);
    BINE_PTR_FIELD(BineGpuVoidFn, mouse_capture);
    BINE_PTR_FIELD(BineGpuFloatFn, frame_aspect);
    BINE_PTR_FIELD(BineGpuU64Fn, camera_state);
    BINE_PTR_FIELD(BineGpuVoidIntFn, free_camera);
    BINE_PTR_FIELD(BineGpuCamLookFn, camera_look);
    BINE_PTR_FIELD(BineGpuIntSetFn, mouse_look_enable);
    BINE_PTR_FIELD(BineGpuVoidIntFn, pointer_wanted);
    BINE_PTR_FIELD(BineGpuVoidIntFn, world_active);
    BINE_PTR_FIELD(BineGpuU64Fn, world_us);
    BINE_PTR_FIELD(BineGpuVoidIntFn, video_active);
    BINE_PTR_FIELD(BineGpuVoidIntFn, video_skip);
    BINE_PTR_FIELD(BineGpuPadFilterFn, filter_pad);
    BINE_PTR_FIELD(BineGpuTextBeginFn, text_input_begin);
    BINE_PTR_FIELD(BineGpuTextPollFn, text_input_poll);
    BINE_PTR_FIELD(BineGpuTrophySetupFn, trophy_setup);
    BINE_PTR_FIELD(BineGpuTrophyUnlockFn, trophy_unlock);
    BINE_PTR_FIELD(BineGpuOverlayBannerFn, overlay_banner);
    BINE_PTR_FIELD(BineGpuAddEventFilterFn, add_event_filter);
    BINE_PTR_FIELD(BineGpuAddPadFilterFn, add_pad_filter);
    BINE_PTR_FIELD(BineGpuAddPtrQueryFn, add_pointer_query);
    BINE_PTR_FIELD(BineGpuVoidFn, apply_ready_preset);
    BINE_PTR_FIELD(BineGpuEnvKindFn, env_var_kind);
    BINE_PTR_FIELD(BineGpuDumpWritesFn, dump_guest_writes);
    BINE_PTR_FIELD(const int *, coherence_census);
    BINE_PTR_FIELD(const int *, writer_census);
    BINE_PTR_FIELD(BineGpuCohNoteWriteFn, coherence_note_write);
    BINE_PTR_FIELD(BineGpuCohWriteFn, writer_note_write);
    BINE_PTR_FIELD(BineGpuTool3Fn, export_shader_recipes);
    BINE_PTR_FIELD(BineGpuTool3Fn, filter_shader_recipes);
    BINE_PTR_FIELD(BineGpuImportFn, import_shader_recipes);
    BINE_PTR_FIELD(BineGpuTool1Fn, rebuild_shader_cache);
    BINE_PTR_FIELD(BineGpuVoidIntFn, rebuild_shader_caches);
    BINE_PTR_FIELD(BineGpuMergeFn, merge_shader_metas);
    BINE_PTR_FIELD(BineGpuPredictFn, predict_shaders_test);
    BINE_PTR_FIELD(BineGpuMergeFn, merge_shader_packs);
    BINE_PTR_FIELD(BineGpuTool3Fn, meta_reconstruct_test);
    BINE_PTR_FIELD(BineGpuTool1Fn, spec_census);
    BINE_PTR_FIELD(BineGpuTool2Fn, scan_shaders);
    BINE_PTR_FIELD(BineGpuTool3Fn, precompile);
    BINE_PTR_FIELD(BineGpuTool2Fn, shader_stats);
    BINE_PTR_FIELD(void *, user_data);
} BineGpuHostApi;
BINE_STATIC_ASSERT(sizeof(BineGpuHostApi) == 464u, "BineGpuHostApi must be 464 bytes");

typedef const BineGpuHostApi *(*BineGetGpuHostApiFn)(void);


/* Core API table provided by bine to a frontend module at init(). */
struct BineShaderCoreApi;

typedef struct BineCoreApi {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const BineLogSink *, log_sink);
    BINE_PTR_FIELD(const BineEnvOps *, env_ops);
    BINE_PTR_FIELD(BineCoreLogMessageFn, log_message);
    BINE_PTR_FIELD(BineCoreGetEnvBoolFn, get_env_bool);
    BINE_PTR_FIELD(BineCoreGetEnvIntFn, get_env_int);
    BINE_PTR_FIELD(BineCoreGetEnvStrFn, get_env_str);
    BINE_PTR_FIELD(BineCoreExperimentBitFn, experiment_bit);
    BINE_PTR_FIELD(BineCoreSetGameHintsFn, set_game_hints);
    BINE_PTR_FIELD(BineCoreRegisterGuestMemoryFn, register_guest_memory);
    BINE_PTR_FIELD(BineCoreRegisterModHostFn, register_mod_host);
    BINE_PTR_FIELD(BineCoreNotifyTrophyFn, notify_trophy);
    BINE_PTR_FIELD(BineCoreRegisterDevHostFn2, register_dev_host);
    BINE_PTR_FIELD(const BineCommandSink *, command_sink);
    BINE_PTR_FIELD(void *, user_data);
    BINE_PTR_FIELD(const BineHostSystemOps *, system_ops);
    BINE_PTR_FIELD(const struct BineShaderCoreApi *, shader_core_api);
    uint32_t spirv_header_magic;
    uint32_t pm4_type3_base;
    uint64_t orbis_vaddr_mask;
    BINE_PTR_FIELD(const BineCoherenceOps *, coherence_ops);
    BINE_PTR_FIELD(const BineTelemetryOps *, telemetry_ops);
    BINE_PTR_FIELD(const BineSettingsOps *, settings_ops);
    BINE_PTR_FIELD(const BineReadyOps *, ready_ops);
    BINE_PTR_FIELD(const BineGameVkDirectOps *, game_vk_ops);
    BINE_PTR_FIELD(const BineRenderHostOps *, render_ops);
    BINE_PTR_FIELD(const BineGpuHostApi *, gpu_host);
    BINE_PTR_FIELD(BineCoreRegisterReadyShadowFn, register_ready_shadow);
    BINE_PTR_FIELD(BineCoreRegisterFrontendUiHooksFn, register_frontend_hooks);
    BINE_PTR_FIELD(const BinePs4RuntimeOps *, ps4_runtime_ops);
} BineCoreApi;

BINE_STATIC_ASSERT(sizeof(BineCoreApi) == 232u, "BineCoreApi must be 232 bytes");
BINE_STATIC_ASSERT(offsetof(BineCoreApi, log_sink) == 8u,
                   "BineCoreApi::log_sink must be at offset 8");
BINE_STATIC_ASSERT(offsetof(BineCoreApi, set_game_hints) == 64u,
                   "BineCoreApi::set_game_hints must be at offset 64");
BINE_STATIC_ASSERT(offsetof(BineCoreApi, command_sink) == 104u,
                   "BineCoreApi::command_sink must be at offset 104");
BINE_STATIC_ASSERT(offsetof(BineCoreApi, user_data) == 112u,
                   "BineCoreApi::user_data must be at offset 112");
BINE_STATIC_ASSERT(offsetof(BineCoreApi, system_ops) == 120u,
                   "BineCoreApi::system_ops must be at offset 120");
BINE_STATIC_ASSERT(offsetof(BineCoreApi, shader_core_api) == 128u,
                   "BineCoreApi::shader_core_api must be at offset 128");

/* Image load / execution descriptors passed to BineFrontendModule::load_image / run. */
typedef struct BineFrontendImageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const char *, image_path);
    BINE_PTR_FIELD(const char *, title_id);
    BINE_PTR_FIELD(const char *, user_dir);
    BINE_PTR_FIELD(const char *, game_dir);
    uint32_t sdk_version;
    uint32_t reserved;
} BineFrontendImageDesc;

BINE_STATIC_ASSERT(sizeof(BineFrontendImageDesc) == 48u,
                   "BineFrontendImageDesc must be 48 bytes");

typedef int (*BineFrontendInitFn)(const BineCoreApi *core_api);
typedef void (*BineFrontendShutdownFn)(void);
typedef int (*BineFrontendLoadImageFn)(const BineFrontendImageDesc *desc);
typedef int (*BineFrontendRunFn)(int argc, char **argv);
typedef int (*BineFrontendHandleFaultFn)(void *ucontext, void *fault_address);
typedef int (*BineFrontendPollInputFn)(void);
typedef const BineGuestMemoryOps *(*BineFrontendGetMemoryOpsFn)(void);
typedef const BineGameHints *(*BineFrontendGetGameHintsFn)(void);
typedef const BineModHostOps *(*BineFrontendGetModHostOpsFn)(void);
typedef const BineRuntimeServices *(*BineFrontendGetRuntimeServicesFn)(void);

/* Platform/CPU frontend module exported via `BineFrontendGetModule`. */
typedef struct BineFrontendModule {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const char *, frontend_id);
    BINE_PTR_FIELD(const char *, frontend_name);
    uint32_t frontend_version;
    uint32_t flags;
    BINE_PTR_FIELD(BineFrontendInitFn, init);
    BINE_PTR_FIELD(BineFrontendShutdownFn, shutdown);
    BINE_PTR_FIELD(BineFrontendLoadImageFn, load_image);
    BINE_PTR_FIELD(BineFrontendRunFn, run);
    BINE_PTR_FIELD(BineFrontendHandleFaultFn, handle_fault);
    BINE_PTR_FIELD(BineFrontendPollInputFn, poll_input);
    BINE_PTR_FIELD(BineFrontendGetMemoryOpsFn, get_memory_ops);
    BINE_PTR_FIELD(BineFrontendGetGameHintsFn, get_game_hints);
    BINE_PTR_FIELD(BineFrontendGetModHostOpsFn, get_mod_host_ops);
    BINE_PTR_FIELD(BineFrontendGetRuntimeServicesFn, get_runtime_services);
    BINE_PTR_FIELD(void *, user_data);
} BineFrontendModule;

BINE_STATIC_ASSERT(sizeof(BineFrontendModule) == 120u, "BineFrontendModule must be 120 bytes");
BINE_STATIC_ASSERT(offsetof(BineFrontendModule, init) == 32u,
                   "BineFrontendModule::init must be at offset 32");
BINE_STATIC_ASSERT(offsetof(BineFrontendModule, get_memory_ops) == 80u,
                   "BineFrontendModule::get_memory_ops must be at offset 80");
BINE_STATIC_ASSERT(offsetof(BineFrontendModule, user_data) == 112u,
                   "BineFrontendModule::user_data must be at offset 112");

typedef const BineFrontendModule *(*BineFrontendGetModuleFn)(uint32_t sdk_abi_version);

/* Zero-initialization helpers for ABI forward compatibility. */
static inline void bine_guest_memory_ops_init(BineGuestMemoryOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_game_hints_init(BineGameHints *hints) {
    if (hints == NULL) {
        return;
    }
    bine_base_zero(hints, sizeof(*hints));
    hints->struct_size = (uint32_t)sizeof(*hints);
    hints->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_mod_host_ops_init(BineModHostOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_command_sink_init(BineCommandSink *sink) {
    if (sink == NULL) {
        return;
    }
    bine_base_zero(sink, sizeof(*sink));
    sink->struct_size = (uint32_t)sizeof(*sink);
    sink->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_runtime_services_init(BineRuntimeServices *svc) {
    if (svc == NULL) {
        return;
    }
    bine_base_zero(svc, sizeof(*svc));
    svc->struct_size = (uint32_t)sizeof(*svc);
    svc->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_host_system_ops_init(BineHostSystemOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_core_api_init(BineCoreApi *api) {
    if (api == NULL) {
        return;
    }
    bine_base_zero(api, sizeof(*api));
    api->struct_size = (uint32_t)sizeof(*api);
    api->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_frontend_image_desc_init(BineFrontendImageDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_frontend_module_init(BineFrontendModule *mod) {
    if (mod == NULL) {
        return;
    }
    bine_base_zero(mod, sizeof(*mod));
    mod->struct_size = (uint32_t)sizeof(*mod);
    mod->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_coherence_ops_init(BineCoherenceOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_telemetry_ops_init(BineTelemetryOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_settings_ops_init(BineSettingsOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_ready_ops_init(BineReadyOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_game_vk_direct_ops_init(BineGameVkDirectOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_render_host_ops_init(BineRenderHostOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_gpu_host_api_init(BineGpuHostApi *api) {
    if (api == NULL) {
        return;
    }
    bine_base_zero(api, sizeof(*api));
    api->struct_size = (uint32_t)sizeof(*api);
    api->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_ready_shadow_ops_init(BineReadyShadowOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_frontend_ui_hooks_init(BineFrontendUiHooks *hooks) {
    if (hooks == NULL) {
        return;
    }
    bine_base_zero(hooks, sizeof(*hooks));
    hooks->struct_size = (uint32_t)sizeof(*hooks);
    hooks->abi_version = BINE_FRONTEND_ABI_VERSION;
}

static inline void bine_ps4_runtime_ops_init(BinePs4RuntimeOps *ops) {
    if (ops == NULL) {
        return;
    }
    bine_base_zero(ops, sizeof(*ops));
    ops->struct_size = (uint32_t)sizeof(*ops);
    ops->abi_version = BINE_FRONTEND_ABI_VERSION;
}

BINE_EXTERN_C_END

#endif /* BINE_FRONTEND_H */

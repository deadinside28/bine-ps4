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
typedef void (*BineRtToypadLightsFn)(uint32_t out[3]);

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
    BINE_PTR_FIELD(BineRtToypadLightsFn, toypad_lights);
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
} BineCoreApi;

BINE_STATIC_ASSERT(sizeof(BineCoreApi) == 152u, "BineCoreApi must be 152 bytes");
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

BINE_EXTERN_C_END

#endif /* BINE_FRONTEND_H */

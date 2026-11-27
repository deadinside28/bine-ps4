// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Central C++ bridge over `include/bine/frontend.h`:
//   - Eliminates direct `runtime_*` symbol imports from core `gpu/` subsystems.
//   - Eliminates `#include "games/game_profile.h"` via `BineGameHints`.
//   - Keeps hot-path access to `BineGuestMemoryOps` and `BineGameHints` at a single pointer load.
#pragma once

#include <atomic>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include "bine/base.h"
#include "bine/frontend.h"
#include "shim/bb_env.h"

namespace BineHost {

using GameProfileSelectFn = void (*)(const char* serial);
using ToypadLightsFn = void (*)(std::uint32_t out[3]);

namespace detail {
extern std::atomic<const BineGuestMemoryOps*> g_guest_memory;
extern std::atomic<const BineModHostOps*> g_mod_host;
extern std::atomic<const BineGameHints*> g_game_hints;
extern std::atomic<const BineRuntimeServices*> g_runtime_services;
extern std::atomic<const BineCoreApi*> g_core_api;
extern std::atomic<GameProfileSelectFn> g_profile_select;
inline std::atomic<ToypadLightsFn> g_toypad_lights{nullptr};
extern std::atomic<const BineFrontendUiHooks*> g_frontend_hooks;
extern BineGuestMemoryOps g_default_guest_memory;
extern BineModHostOps g_default_mod_host;
extern BineGameHints g_default_game_hints;
extern BineRuntimeServices g_default_runtime_services;
extern BineFrontendUiHooks g_default_frontend_hooks;
extern thread_local sigjmp_buf* g_fallback_fault_recover;
} // namespace detail

void RegisterGuestMemory(const BineGuestMemoryOps* ops) noexcept;
void RegisterModHost(const BineModHostOps* ops) noexcept;
void RegisterGameHints(const BineGameHints* hints) noexcept;
void RegisterRuntimeServices(const BineRuntimeServices* svc) noexcept;
void RegisterCoreApi(const BineCoreApi* api) noexcept;
const BineCoreApi* EnsureStandaloneCoreApi(const BineShaderCoreApi* shader_core_api) noexcept;
void RegisterGameProfileSelector(GameProfileSelectFn fn) noexcept;
int RegisterFrontendUiHooks(const BineFrontendUiHooks* hooks) noexcept;

/// Hot-path table pointers (safe to cache locally in per-frame / per-draw callers).
[[nodiscard]] inline const BineGuestMemoryOps* GuestMemory() noexcept {
    return detail::g_guest_memory.load(std::memory_order_acquire);
}

[[nodiscard]] inline const BineModHostOps* ModHost() noexcept {
    return detail::g_mod_host.load(std::memory_order_acquire);
}

[[nodiscard]] inline const BineGameHints* GameHints() noexcept {
    return detail::g_game_hints.load(std::memory_order_acquire);
}

[[nodiscard]] inline const BineRuntimeServices* RuntimeServices() noexcept {
    return detail::g_runtime_services.load(std::memory_order_acquire);
}

[[nodiscard]] inline const BineCoreApi* CoreApi() noexcept {
    return detail::g_core_api.load(std::memory_order_acquire);
}

// ---- Guest memory zero-overhead inline wrappers -----------------------------------------------

[[nodiscard]] inline int IsMapped(std::uintptr_t address, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->is_mapped) ? ops->is_mapped(static_cast<std::uint64_t>(address), size) : 0;
}

[[nodiscard]] inline int VmaInfo(std::uintptr_t address, int* out_prot, int* out_type,
                                 std::uintptr_t* out_end) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (!ops || !ops->vma_info) {
        return 0;
    }
    int32_t prot = 0;
    int32_t type = 0;
    uint64_t end = 0;
    const int rc = ops->vma_info(static_cast<std::uint64_t>(address), &prot, &type, &end);
    if (out_prot) {
        *out_prot = static_cast<int>(prot);
    }
    if (out_type) {
        *out_type = static_cast<int>(type);
    }
    if (out_end) {
        *out_end = static_cast<std::uintptr_t>(end);
    }
    return rc;
}

[[nodiscard]] inline int RegionInfo(std::uintptr_t address, std::uintptr_t* out_start,
                                    std::uintptr_t* out_end, int* out_mapped) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (!ops || !ops->region_info) {
        return 0;
    }
    uint64_t start = 0;
    uint64_t end = 0;
    int32_t mapped = 0;
    const int rc = ops->region_info(static_cast<std::uint64_t>(address), &start, &end, &mapped);
    if (out_start) {
        *out_start = static_cast<std::uintptr_t>(start);
    }
    if (out_end) {
        *out_end = static_cast<std::uintptr_t>(end);
    }
    if (out_mapped) {
        *out_mapped = static_cast<int>(mapped);
    }
    return rc;
}

[[nodiscard]] inline int DirectPhys(std::uintptr_t address, std::uint64_t* out_phys,
                                    std::uintptr_t* out_end) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (!ops || !ops->direct_phys) {
        return 0;
    }
    uint64_t phys = 0;
    uint64_t end = 0;
    const int rc = ops->direct_phys(static_cast<std::uint64_t>(address), &phys, &end);
    if (out_phys) {
        *out_phys = phys;
    }
    if (out_end) {
        *out_end = static_cast<std::uintptr_t>(end);
    }
    return rc;
}

[[nodiscard]] inline const std::uint64_t* MemoryGeneration() noexcept {
    static const std::uint64_t zero = 0;
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->memory_generation) ? ops->memory_generation() : &zero;
}

[[nodiscard]] inline int PoolFd() noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->pool_fd) ? ops->pool_fd() : -1;
}

inline void SetTrap(std::uintptr_t address, std::uint64_t size, unsigned reason, int enable) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_trap) {
        ops->set_trap(static_cast<std::uint64_t>(address), size, static_cast<uint32_t>(reason),
                      static_cast<int32_t>(enable));
    }
}

[[nodiscard]] inline unsigned TrapReasons(std::uintptr_t address) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->trap_reasons)
               ? static_cast<unsigned>(ops->trap_reasons(static_cast<std::uint64_t>(address)))
               : 0u;
}

[[nodiscard]] inline int TrapCovered(std::uintptr_t address, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->trap_covered)
               ? ops->trap_covered(static_cast<std::uint64_t>(address), size)
               : 0;
}

[[nodiscard]] inline sigjmp_buf** FaultRecoverSlot() noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->fault_recover_slot) {
        void** slot = ops->fault_recover_slot();
        if (slot) {
            return reinterpret_cast<sigjmp_buf**>(slot);
        }
    }
    return &detail::g_fallback_fault_recover;
}

[[nodiscard]] inline sigjmp_buf* GetFaultRecover() noexcept {
    return *FaultRecoverSlot();
}

inline void SetFaultRecover(sigjmp_buf* buf) noexcept {
    *FaultRecoverSlot() = buf;
}

struct ScopedFaultRecover {
    sigjmp_buf** slot;
    sigjmp_buf* saved;
    explicit ScopedFaultRecover(sigjmp_buf* next) noexcept
        : slot{FaultRecoverSlot()}, saved{*slot} {
        *slot = next;
    }
    ~ScopedFaultRecover() {
        *slot = saved;
    }
    ScopedFaultRecover(const ScopedFaultRecover&) = delete;
    ScopedFaultRecover& operator=(const ScopedFaultRecover&) = delete;
};

[[nodiscard]] inline std::uint64_t TscFrequency() noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->tsc_frequency) {
        const std::uint64_t hz = ops->tsc_frequency();
        if (hz != 0) {
            return hz;
        }
    }
    return 1000000000ull;
}

[[nodiscard]] inline std::uint64_t ClampRange(std::uintptr_t address, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->clamp_range) ? ops->clamp_range(static_cast<std::uint64_t>(address), size)
                                     : 0;
}

inline void ReadBacking(std::uintptr_t address, void* out_data, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->read_backing) {
        ops->read_backing(static_cast<std::uint64_t>(address), out_data, size);
    }
}

[[nodiscard]] inline int WriteBacking(std::uintptr_t address, const void* data,
                                      std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->write_backing)
               ? ops->write_backing(static_cast<std::uint64_t>(address), data, size)
               : 0;
}

[[nodiscard]] inline void* BackingPointer(std::uint64_t phys) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    return (ops && ops->backing_pointer) ? ops->backing_pointer(phys) : nullptr;
}

inline void GpuProtect(std::uintptr_t address, std::uint64_t size, int read, int write) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->gpu_protect) {
        ops->gpu_protect(static_cast<std::uint64_t>(address), size, static_cast<int32_t>(read),
                         static_cast<int32_t>(write));
    }
}

inline void SetWriteWatch(std::uintptr_t address, std::uint64_t size, int watch) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_write_watch) {
        ops->set_write_watch(static_cast<std::uint64_t>(address), size,
                             static_cast<int32_t>(watch));
    }
}

inline void SetGpuHooks(BineGuestRangeCallback map, BineGuestRangeCallback unmap,
                        BineGuestRangeCallback invalidate) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_gpu_hooks) {
        ops->set_gpu_hooks(map, unmap, invalidate);
    }
}

inline void SetNoteWriteHook(BineGuestRangeCallback note) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_note_write_hook) {
        ops->set_note_write_hook(note);
    }
}

inline void SetCpuWriteHook(BineGuestRangeCallback hook) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_cpu_write_hook) {
        ops->set_cpu_write_hook(hook);
    }
}

inline void SetChunkBumpHook(BineGuestRangeCallback hook) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_chunk_bump_hook) {
        ops->set_chunk_bump_hook(hook);
    }
}

inline void SetGuestChunkAllocator(BineGuestChunkAllocCallback alloc) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_guest_chunk_allocator) {
        ops->set_guest_chunk_allocator(alloc);
    }
}

inline void SetGuestChunkWhole(int whole) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_guest_chunk_whole) {
        ops->set_guest_chunk_whole(static_cast<int32_t>(whole));
    }
}

inline void SetGuestChunkPrivate(BineGuestChunkImportCallback import_fn) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_guest_chunk_private) {
        ops->set_guest_chunk_private(import_fn);
    }
}

inline void SetGuestChunkFree(BineGuestRangeCallback free_chunk) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_guest_chunk_free) {
        ops->set_guest_chunk_free(free_chunk);
    }
}

inline void SetGuestLazy(int lazy) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_guest_lazy) {
        ops->set_guest_lazy(static_cast<int32_t>(lazy));
    }
}

inline void NotePinned(std::uint64_t phys, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->note_pinned) {
        ops->note_pinned(phys, size);
    }
}

inline void DiscardDirect(std::uint64_t phys, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->discard_direct) {
        ops->discard_direct(phys, size);
    }
}

inline void SetHostOnlyAllocations(std::uint64_t mask) noexcept {
    const BineGuestMemoryOps* ops = GuestMemory();
    if (ops && ops->set_host_only_allocations) {
        ops->set_host_only_allocations(mask);
    }
}

// ---- Mod host inline wrappers ----------------------------------------------------------------

[[nodiscard]] inline bool HasModHost() noexcept {
    const BineModHostOps* m = ModHost();
    return m && m->mods_count != nullptr;
}

[[nodiscard]] inline int ModsCount() noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_count) ? m->mods_count() : 0;
}

[[nodiscard]] inline const char* ModsRoot() noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_root) ? m->mods_root() : "";
}

[[nodiscard]] inline const char* ModsFolder(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_folder) ? m->mods_folder(index) : nullptr;
}

[[nodiscard]] inline const char* ModsName(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_name) ? m->mods_name(index) : "";
}

[[nodiscard]] inline const char* ModsContentRoot(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_content_root) ? m->mods_content_root(index) : nullptr;
}

[[nodiscard]] inline const char* ModsVersion(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_version) ? m->mods_version(index) : "";
}

[[nodiscard]] inline const char* ModsAuthor(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_author) ? m->mods_author(index) : "";
}

[[nodiscard]] inline const char* ModsDescription(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_description) ? m->mods_description(index) : "";
}

[[nodiscard]] inline const char* ModsStatus(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_status) ? m->mods_status(index) : "";
}

[[nodiscard]] inline int ModsEnabled(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_enabled) ? m->mods_enabled(index) : 0;
}

[[nodiscard]] inline int ModsUsable(int index) noexcept {
    const BineModHostOps* m = ModHost();
    if (!m) {
        return 0;
    }
    if (m->mods_usable) {
        return m->mods_usable(index);
    }
    return m->mods_enabled ? m->mods_enabled(index) : 0;
}

[[nodiscard]] inline int ModsLocked(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_locked) ? m->mods_locked(index) : 0;
}

[[nodiscard]] inline int ModsApplied(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_applied) ? m->mods_applied(index) : 0;
}

[[nodiscard]] inline int ModsMovable(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_movable) ? m->mods_movable(index) : 0;
}

[[nodiscard]] inline int ModsPriority(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_priority) ? m->mods_priority(index) : 0;
}

[[nodiscard]] inline int ModsFiles(int index) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_files) ? m->mods_files(index) : 0;
}

[[nodiscard]] inline bool CanSetModEnabled() noexcept {
    const BineModHostOps* m = ModHost();
    return m && m->mods_set_enabled != nullptr;
}

inline int ModsSetEnabled(int index, int enabled) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_set_enabled) ? m->mods_set_enabled(index, enabled) : 0;
}

[[nodiscard]] inline bool CanMoveMod() noexcept {
    const BineModHostOps* m = ModHost();
    return m && m->mods_move != nullptr;
}

inline int ModsMove(int index, int delta) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_move) ? m->mods_move(index, delta) : 0;
}

[[nodiscard]] inline int ModsChanged() noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_changed) ? m->mods_changed() : 0;
}

[[nodiscard]] inline int ModsConflictCount() noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_conflict_count) ? m->mods_conflict_count() : 0;
}

inline int ModsConflict(int index, char* path, std::size_t path_size, char* loser,
                        std::size_t loser_size, char* winner, std::size_t winner_size) noexcept {
    const BineModHostOps* m = ModHost();
    return (m && m->mods_conflict)
               ? m->mods_conflict(index, path, path_size, loser, loser_size, winner, winner_size)
               : 0;
}

// ---- Runtime auxiliary services inline wrappers ----------------------------------------------

[[nodiscard]] inline std::uint64_t ProcessTimeUs() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->process_time_us) ? s->process_time_us() : 0;
}

[[nodiscard]] inline std::uint64_t ProcessTimeCounter() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->process_time_counter) ? s->process_time_counter() : 0;
}

[[nodiscard]] inline std::int32_t* GuestErrnoPtr() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->guest_errno_ptr) ? s->guest_errno_ptr() : nullptr;
}

inline void ThreadAttachHost(const char* name) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->thread_attach_host) {
        s->thread_attach_host(name);
    }
}

[[nodiscard]] inline bool IsRestarting() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    const volatile int32_t* p = (s && s->restarting_ptr) ? s->restarting_ptr() : nullptr;
    return p && *p != 0;
}

inline void FaultWait(const char* what) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->fault_wait) {
        s->fault_wait(what);
    }
}

inline void RewatchWriteNow(std::uint64_t address) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->rewatch_write_now) {
        s->rewatch_write_now(address);
    }
}

inline void RewatchReport() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->rewatch_report) {
        s->rewatch_report();
    }
}

inline int FileHostPath(const char* guest, char* out, std::size_t size) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->file_host_path) ? s->file_host_path(guest, out, size) : -1;
}

inline int PadPrompt(const char* name, int prefer_mouse, char* label, int size) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->pad_prompt) ? s->pad_prompt(name, prefer_mouse, label, size) : 0;
}

[[nodiscard]] inline unsigned PadPromptGeneration() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->pad_prompt_generation) ? static_cast<unsigned>(s->pad_prompt_generation()) : 0u;
}

[[nodiscard]] inline int PadPromptDevice() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->pad_prompt_device) ? s->pad_prompt_device() : 0;
}

[[nodiscard]] inline int PadMouseLook() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->pad_mouse_look) ? s->pad_mouse_look() : 0;
}

[[nodiscard]] inline int PadSteamOnly() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->pad_steam_only) ? s->pad_steam_only() : 0;
}

[[nodiscard]] inline std::uint64_t HeapGrowths() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->heap_growths) ? s->heap_growths() : 0;
}

inline void SleepStats(std::uint64_t* calls, std::uint64_t* ns) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->sleep_stats) {
        s->sleep_stats(calls, ns);
    } else {
        if (calls) *calls = 0;
        if (ns) *ns = 0;
    }
}

inline void TrapStats(std::uint64_t* wait_ns, std::uint64_t* apply_ns, std::uint64_t* calls,
                      std::uint64_t* bytes) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->trap_stats) {
        s->trap_stats(wait_ns, apply_ns, calls, bytes);
    } else {
        if (wait_ns) *wait_ns = 0;
        if (apply_ns) *apply_ns = 0;
        if (calls) *calls = 0;
        if (bytes) *bytes = 0;
    }
}

inline void WaitReport(double frames) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->wait_report) {
        s->wait_report(frames);
    }
}

[[nodiscard]] inline std::uint64_t DisabledOptimizations() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    const uint64_t* p = (s && s->disabled_optimizations_ptr) ? s->disabled_optimizations_ptr() : nullptr;
    return p ? __atomic_load_n(p, __ATOMIC_RELAXED) : 0ull;
}

[[nodiscard]] inline std::uint64_t ExperimentBits() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    const uint64_t* p = (s && s->experiment_bits_ptr) ? s->experiment_bits_ptr() : nullptr;
    return p ? __atomic_load_n(p, __ATOMIC_RELAXED) : 0ull;
}

[[nodiscard]] inline void* LowMap(std::size_t size, int prot) noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    return (s && s->low_map) ? s->low_map(size, prot) : nullptr;
}

inline void RestartRuntime() noexcept {
    const BineRuntimeServices* s = RuntimeServices();
    if (s && s->restart) {
        s->restart();
    }
}

inline void RegisterToypadLights(ToypadLightsFn fn) noexcept {
    detail::g_toypad_lights.store(fn, std::memory_order_release);
}

inline void ToypadLights(std::uint32_t out[3]) noexcept {
    const ToypadLightsFn fn = detail::g_toypad_lights.load(std::memory_order_acquire);
    if (fn) {
        fn(out);
    }
}

// ---- Game hints inline wrappers (replaces #include "games/game_profile.h") --------------------

inline void SelectGameProfile(const char* serial) noexcept {
    const GameProfileSelectFn fn = detail::g_profile_select.load(std::memory_order_acquire);
    if (fn) {
        fn(serial);
    }
}

[[nodiscard]] inline bool HasActiveGame() noexcept {
    const BineGameHints* h = GameHints();
    return h && (h->flags & BINE_HINT_ACTIVE) != 0;
}

[[nodiscard]] inline std::uint64_t BufferCopyShader() noexcept {
    const BineGameHints* h = GameHints();
    return h ? h->buffer_copy_shader : 0ull;
}

[[nodiscard]] inline bool ShaderV2Compute() noexcept {
    const BineGameHints* h = GameHints();
    if (!h || (h->flags & BINE_HINT_ACTIVE) == 0) {
        return true;
    }
    return (h->flags & BINE_HINT_SHADER_V2_COMPUTE) != 0;
}

[[nodiscard]] inline bool IndirectDrawGuard() noexcept {
    const BineGameHints* h = GameHints();
    if (!h || (h->flags & BINE_HINT_ACTIVE) == 0) {
        return true;
    }
    return (h->flags & BINE_HINT_INDIRECT_DRAW_GUARD) != 0;
}

[[nodiscard]] inline bool CameraAspect() noexcept {
    const BineGameHints* h = GameHints();
    return h && (h->flags & BINE_HINT_CAMERA_ASPECT) != 0;
}

[[nodiscard]] inline bool DisplayFsr1() noexcept {
    const BineGameHints* h = GameHints();
    return h && (h->flags & BINE_HINT_DISPLAY_FSR1) != 0;
}

[[nodiscard]] inline bool DisplayBgra() noexcept {
    const BineGameHints* h = GameHints();
    return h && (h->flags & BINE_HINT_DISPLAY_BGRA) != 0;
}

[[nodiscard]] inline const char* GameProfileName() noexcept {
    const BineGameHints* h = GameHints();
    return (h && h->profile_name[0] != '\0') ? h->profile_name : "";
}

[[nodiscard]] inline int EnvSwitch(const char* name) noexcept {
    return bb_env(name) == nullptr ? -1 : (bb_env_on(name) != 0 ? 1 : 0);
}

[[nodiscard]] inline bool V2DeferLaneSelect() noexcept {
    static const int env = EnvSwitch("BB_V2_DEFER_LANE_SELECT");
    if (env >= 0) {
        return env != 0;
    }
    const BineGameHints* h = GameHints();
    if (!h || (h->flags & BINE_HINT_ACTIVE) == 0 ||
        (h->flags & BINE_HINT_HAS_V2_DEFER_LANE_SEL) == 0) {
        return true;
    }
    return (h->flags & BINE_HINT_V2_DEFER_LANE_SELECT) != 0;
}

[[nodiscard]] inline bool V2LaneRegions() noexcept {
    static const int env = EnvSwitch("BB_V2_LANE_REGIONS");
    if (env >= 0) {
        return env != 0;
    }
    const BineGameHints* h = GameHints();
    if (!h || (h->flags & BINE_HINT_ACTIVE) == 0 ||
        (h->flags & BINE_HINT_HAS_V2_LANE_REGIONS) == 0) {
        return true;
    }
    return (h->flags & BINE_HINT_V2_LANE_REGIONS) != 0;
}

[[nodiscard]] inline bool V2AccessWords() noexcept {
    return bb_env_on("BB_V2_ACCESS_WORDS") != 0;
}

[[nodiscard]] inline bool V2ExportF16Direct() noexcept {
    return bb_env_on("BB_V2_EXPORT_F16_DIRECT") != 0;
}

[[nodiscard]] inline bool IsDynamicWriter(std::uint64_t guest_rip) noexcept {
    const BineGameHints* h = GameHints();
    if (!h || (h->flags & BINE_HINT_ACTIVE) == 0) {
        return false;
    }
    if (h->is_dynamic_writer) {
        return h->is_dynamic_writer(guest_rip) != 0;
    }
    for (uint32_t i = 0; i < h->dynamic_writer_count; ++i) {
        const auto& r = h->dynamic_writers[i];
        if (guest_rip >= r.begin && guest_rip < r.end) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool HasInstallHooks() noexcept {
    const BineGameHints* h = GameHints();
    return h && (h->flags & BINE_HINT_ACTIVE) != 0 && h->install_hooks != nullptr;
}

inline void InstallGameHooks(void (*fresh_range)(std::uint64_t, std::uint64_t),
                             void (*dead_range)(std::uint64_t, std::uint64_t),
                             void (*live_range)(std::uint64_t, std::uint64_t)) noexcept {
    const BineGameHints* h = GameHints();
    if (!h || !h->install_hooks) {
        return;
    }
    BineGameHookServices svc{};
    svc.struct_size = static_cast<uint32_t>(sizeof(svc));
    svc.abi_version = BINE_FRONTEND_ABI_VERSION;
    svc.fresh_range = fresh_range;
    svc.dead_range = dead_range;
    svc.live_range = live_range;
    h->install_hooks(&svc);
}

[[nodiscard]] inline std::span<const BineReplacementShaderDesc> ReplacementShaders() noexcept {
    const BineGameHints* h = GameHints();
    if (!h || !h->replacement_shaders || h->replacement_shader_count == 0) {
        return {};
    }
    return {h->replacement_shaders, h->replacement_shader_count};
}

[[nodiscard]] inline std::span<const BineNamedCodeDesc> ModFunctions() noexcept {
    const BineGameHints* h = GameHints();
    if (!h || !h->mod_functions || h->mod_function_count == 0) {
        return {};
    }
    return {h->mod_functions, h->mod_function_count};
}

inline void NoteGpuWrite(std::uint64_t address, std::uint64_t size, std::uint32_t tid,
                         std::uint32_t source) noexcept {
    const BineFrontendUiHooks* h = detail::g_frontend_hooks.load(std::memory_order_acquire);
    if (h && h->note_gpu_write) {
        h->note_gpu_write(address, size, tid, source);
    }
}

inline void NoteMirrorCopy(std::uint64_t address, std::uint64_t size) noexcept {
    const BineFrontendUiHooks* h = detail::g_frontend_hooks.load(std::memory_order_acquire);
    if (h && h->note_mirror_copy) {
        h->note_mirror_copy(address, size);
    }
}

inline void ApplyGameEffects() noexcept {
    const BineFrontendUiHooks* h = detail::g_frontend_hooks.load(std::memory_order_acquire);
    if (h && h->apply_game_effects) {
        h->apply_game_effects();
    }
}

[[nodiscard]] inline int32_t FrameRateLimit() noexcept {
    const BineFrontendUiHooks* h = detail::g_frontend_hooks.load(std::memory_order_acquire);
    return (h && h->frame_rate_limit) ? h->frame_rate_limit() : 0;
}

inline void FrameRateSetLimit(int32_t fps) noexcept {
    const BineFrontendUiHooks* h = detail::g_frontend_hooks.load(std::memory_order_acquire);
    if (h && h->frame_rate_set_limit) {
        h->frame_rate_set_limit(fps);
    }
}

[[nodiscard]] inline bool InstallGuestCodeHook(void* address, const uint8_t* expected_bytes,
                                               size_t expected_len, uint64_t tag, void* hook_fn,
                                               size_t skip_bytes = 0) noexcept {
    const BineFrontendUiHooks* h = detail::g_frontend_hooks.load(std::memory_order_acquire);
    return h && h->install_guest_code_hook &&
           h->install_guest_code_hook(reinterpret_cast<uint64_t>(address), expected_bytes,
                                      expected_len, tag, hook_fn, skip_bytes) != 0;
}

} // namespace BineHost

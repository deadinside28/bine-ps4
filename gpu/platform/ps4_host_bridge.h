// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <atomic>
#include <chrono>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>

#ifdef _WIN32
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>
#endif

#include <bine/frontend.h>

#include "platform/game_vk_prof_buckets.h"

namespace BinePs4 {

[[nodiscard]] inline const BineCoherenceOps* Coherence() noexcept {
    return g_coherence_ops.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineTelemetryOps* Telemetry() noexcept {
    return g_telemetry_ops.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineSettingsOps* Settings() noexcept {
    return g_settings_ops.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineReadyOps* Ready() noexcept {
    return g_ready_ops.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineGameVkDirectOps* GameVk() noexcept {
    return g_game_vk_ops.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineRenderHostOps* Render() noexcept {
    return g_render_ops.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineGpuHostApi* GpuHost() noexcept {
    return g_gpu_host.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BinePs4RuntimeOps* Ps4Runtime() noexcept {
    return g_ps4_runtime_ops.load(std::memory_order_acquire);
}

// Forwarded from ps4_core_api.h after CoreApi() is defined.
[[nodiscard]] inline const BineGuestMemoryOps* HostGuestMemory() noexcept;
[[nodiscard]] inline const BineGameHints* HostGameHints() noexcept;
[[nodiscard]] inline const BineModHostOps* HostMods() noexcept;
[[nodiscard]] inline const BineRuntimeServices* HostRuntimeServices() noexcept;

namespace detail {
inline constinit thread_local sigjmp_buf* g_fallback_fault_recover{nullptr};
} // namespace detail

namespace Host {

[[nodiscard]] inline sigjmp_buf** FaultRecoverSlot() noexcept {
    const BineGuestMemoryOps* ops = HostGuestMemory();
    if (ops && ops->fault_recover_slot) {
        void** slot = ops->fault_recover_slot();
        if (slot) {
            return reinterpret_cast<sigjmp_buf**>(slot);
        }
    }
    return &detail::g_fallback_fault_recover;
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
    const BineGuestMemoryOps* ops = HostGuestMemory();
    if (ops && ops->tsc_frequency) {
        const std::uint64_t hz = ops->tsc_frequency();
        if (hz != 0) {
            return hz;
        }
    }
    return 1000000000ull;
}

[[nodiscard]] inline int PoolFd() noexcept {
    const BineGuestMemoryOps* ops = HostGuestMemory();
    return (ops && ops->pool_fd) ? ops->pool_fd() : -1;
}

[[nodiscard]] inline std::uint64_t ClampRange(std::uintptr_t address, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* ops = HostGuestMemory();
    return (ops && ops->clamp_range) ? ops->clamp_range(static_cast<std::uint64_t>(address), size)
                                     : 0;
}

[[nodiscard]] inline void* LowMap(std::size_t size, int prot) noexcept {
    const BineRuntimeServices* s = HostRuntimeServices();
    return (s && s->low_map) ? s->low_map(size, prot) : nullptr;
}

[[nodiscard]] inline std::uint64_t HeapGrowths() noexcept {
    const BineRuntimeServices* s = HostRuntimeServices();
    return (s && s->heap_growths) ? s->heap_growths() : 0;
}

inline void SleepStats(std::uint64_t* calls, std::uint64_t* ns) noexcept {
    const BineRuntimeServices* s = HostRuntimeServices();
    if (s && s->sleep_stats) {
        s->sleep_stats(calls, ns);
    } else {
        if (calls) *calls = 0;
        if (ns) *ns = 0;
    }
}

inline void TrapStats(std::uint64_t* wait_ns, std::uint64_t* apply_ns, std::uint64_t* calls,
                      std::uint64_t* bytes) noexcept {
    const BineRuntimeServices* s = HostRuntimeServices();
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
    const BineRuntimeServices* s = HostRuntimeServices();
    if (s && s->wait_report) {
        s->wait_report(frames);
    }
}

[[nodiscard]] inline std::uint64_t DisabledOptimizations() noexcept {
    const BineRuntimeServices* s = HostRuntimeServices();
    const uint64_t* p =
        (s && s->disabled_optimizations_ptr) ? s->disabled_optimizations_ptr() : nullptr;
    return p ? __atomic_load_n(p, __ATOMIC_RELAXED) : 0ull;
}

[[nodiscard]] inline std::uint64_t ExperimentBits() noexcept {
    const BineRuntimeServices* s = HostRuntimeServices();
    const uint64_t* p = (s && s->experiment_bits_ptr) ? s->experiment_bits_ptr() : nullptr;
    return p ? __atomic_load_n(p, __ATOMIC_RELAXED) : 0ull;
}

[[nodiscard]] inline bool HasActiveGame() noexcept {
    const BineGameHints* h = HostGameHints();
    return h && (h->flags & BINE_HINT_ACTIVE) != 0;
}

[[nodiscard]] inline int IsMapped(std::uint64_t address, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* m = HostGuestMemory();
    return (m && m->is_mapped) ? m->is_mapped(address, size) : 0;
}

[[nodiscard]] inline int VmaInfo(std::uint64_t address, int* prot, int* type,
                                 std::uintptr_t* end) noexcept {
    const BineGuestMemoryOps* m = HostGuestMemory();
    if (!m || !m->vma_info) return 0;
    std::int32_t p = 0, t = 0;
    std::uint64_t e = 0;
    const int rc = m->vma_info(address, &p, &t, &e);
    if (prot) *prot = p;
    if (type) *type = t;
    if (end) *end = static_cast<std::uintptr_t>(e);
    return rc;
}

inline void ReadBacking(std::uint64_t address, void* data, std::uint64_t size) noexcept {
    const BineGuestMemoryOps* m = HostGuestMemory();
    if (m && m->read_backing) m->read_backing(address, data, size);
}

[[nodiscard]] inline int DirectPhys(std::uint64_t address, std::uint64_t* phys,
                                    std::uintptr_t* end) noexcept {
    const BineGuestMemoryOps* m = HostGuestMemory();
    if (!m || !m->direct_phys) return 0;
    std::uint64_t p = 0, e = 0;
    const int rc = m->direct_phys(address, &p, &e);
    if (phys) *phys = p;
    if (end) *end = static_cast<std::uintptr_t>(e);
    return rc;
}

inline void MemoryNoteWrite(std::uint64_t address, std::uint64_t size) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    if (r && r->memory_note_write) r->memory_note_write(address, size);
}

inline void ReWatch(std::uint64_t address) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    if (r && r->re_watch) r->re_watch(address);
}

[[nodiscard]] inline int ExtraDirectMap(std::uint64_t size, std::uint64_t alignment,
                                        void** out) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->extra_direct_map) ? r->extra_direct_map(size, alignment, out) : -1;
}

inline void MemorySetGrow(const std::uint64_t* size_at, std::uint64_t initial) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    if (r && r->memory_set_grow) r->memory_set_grow(size_at, initial);
}

[[nodiscard]] inline int MemoryDeferred(std::uint64_t* phys, std::uint64_t* end) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->memory_deferred) ? r->memory_deferred(phys, end) : 0;
}

[[nodiscard]] inline int MemoryCommit(std::uint64_t phys, std::uint64_t size) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->memory_commit) ? r->memory_commit(phys, size) : -1;
}

[[nodiscard]] inline int MemoryDecommit(std::uint64_t phys, std::uint64_t size) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->memory_decommit) ? r->memory_decommit(phys, size) : -1;
}

inline void MemoryCommitAhead(std::uint64_t phys, std::uint64_t size) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    if (r && r->memory_commit_ahead) r->memory_commit_ahead(phys, size);
}

[[nodiscard]] inline std::uintptr_t MemoryResolve(const char* name) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->memory_resolve) ? static_cast<std::uintptr_t>(r->memory_resolve(name)) : 0;
}

[[nodiscard]] inline int FileTranslate(const char* guest, char* out, std::size_t size) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->file_translate) ? r->file_translate(guest, out, size) : -1;
}

[[nodiscard]] inline const char* FileUserDir() noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    const char* s = (r && r->file_user_dir) ? r->file_user_dir() : nullptr;
    return s ? s : "";
}

[[nodiscard]] inline int SavedataActiveSlot(char* dir, std::size_t size) noexcept {
    const BinePs4RuntimeOps* r = Ps4Runtime();
    return (r && r->savedata_active_slot) ? r->savedata_active_slot(dir, size) : -1;
}

} // namespace Host

namespace Toggle {
inline constexpr std::uint64_t FetchShaderCache = 2;
inline constexpr std::uint64_t PipelinedTasks = 1ull << 38;
inline constexpr std::uint64_t PendingFenceWaits = 1ull << 39;
inline constexpr std::uint64_t PipelinedMemoryWrites = 1ull << 42;

[[nodiscard]] inline bool Disabled(std::uint64_t bit) noexcept {
    return (Host::DisabledOptimizations() & bit) != 0;
}
[[nodiscard]] inline bool Experiment(std::uint64_t bit) noexcept {
    return (Host::ExperimentBits() & bit) != 0;
}
} // namespace Toggle

namespace ChunkEpoch {
inline constexpr unsigned Shift = 16;
inline constexpr std::uintptr_t Limit = std::uintptr_t{1} << 40;
inline constexpr std::uint64_t GlobalFlag = std::uint64_t{1} << 63;

inline void Init() noexcept {
    const BineCoherenceOps* c = Coherence();
    if (c && c->chunk_init) {
        c->chunk_init();
    }
}

enum class Mode : std::int32_t { Off = 0, Shadow = 1, On = 2 };

[[nodiscard]] inline Mode GetMode() noexcept {
    const BineCoherenceOps* c = Coherence();
    if (!c || !c->chunk_epoch_mode) {
        return Mode::Off;
    }
    return static_cast<Mode>(__atomic_load_n(c->chunk_epoch_mode, __ATOMIC_RELAXED));
}

[[nodiscard]] inline const volatile std::uint32_t* Table() noexcept {
    const BineCoherenceOps* c = Coherence();
    return (c && c->chunk_epoch_table)
               ? __atomic_load_n(c->chunk_epoch_table, __ATOMIC_ACQUIRE)
               : nullptr;
}

[[nodiscard]] inline std::uint64_t CpuChangeEpoch() noexcept {
    const BineCoherenceOps* c = Coherence();
    return (c && c->cpu_change_epoch) ? __atomic_load_n(c->cpu_change_epoch, __ATOMIC_ACQUIRE)
                                      : 0ull;
}

[[nodiscard]] inline bool Covers(std::uintptr_t address, std::uint64_t size) noexcept {
    return size != 0 && address < Limit && size <= Limit - address;
}

[[nodiscard]] inline std::uint64_t Digest(std::uintptr_t address, std::uint64_t size) noexcept {
    const volatile std::uint32_t* table = Table();
    if (!table || size == 0 || !Covers(address, size)) {
        return 0;
    }
    const std::uintptr_t first = address >> Shift;
    const std::uintptr_t last = (address + size - 1) >> Shift;
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::uintptr_t c = first; c <= last; ++c) {
        h ^= static_cast<std::uint64_t>(__atomic_load_n(&table[c], __ATOMIC_ACQUIRE));
        h *= 0x100000001b3ull;
    }
    return h & ~GlobalFlag;
}

[[nodiscard]] inline bool Trapped(std::uintptr_t address, std::uint64_t size) noexcept {
    const BineCoherenceOps* c = Coherence();
    return c && c->chunk_trapped && c->chunk_trapped(static_cast<std::uint64_t>(address), size) != 0;
}

inline void Bump(std::uintptr_t address, std::uint64_t size) noexcept {
    const BineCoherenceOps* c = Coherence();
    if (c && c->chunk_bump) {
        c->chunk_bump(static_cast<std::uint64_t>(address), size);
    }
}

struct Stamp {
    std::uint64_t pre_digest = 0;
    std::uint64_t pre_global = 0;
    Mode mode = Mode::Off;

    [[nodiscard]] std::uint64_t Finalize(std::uintptr_t address, std::uint64_t size) const noexcept {
        if (mode == Mode::On && Covers(address, size) && Trapped(address, size) &&
            Digest(address, size) == pre_digest) {
            return pre_digest;
        }
        if (mode == Mode::On) {
            return pre_global | GlobalFlag;
        }
        return pre_global;
    }
};

[[nodiscard]] inline Stamp CaptureStamp(std::uintptr_t address, std::uint64_t size) noexcept {
    Stamp s{};
    const BineCoherenceOps* c = Coherence();
    s.mode = GetMode();
    s.pre_global = (c && c->cpu_change_epoch)
                       ? __atomic_load_n(c->cpu_change_epoch, __ATOMIC_ACQUIRE)
                       : 0ull;
    if (s.mode == Mode::On && Table() != nullptr && Covers(address, size)) {
        s.pre_digest = Digest(address, size);
    }
    return s;
}

[[nodiscard]] inline std::uint64_t StampNow(std::uintptr_t address, std::uint64_t size) noexcept {
    return CaptureStamp(address, size).Finalize(address, size);
}

[[nodiscard]] inline bool StampHolds(std::uint64_t stored, std::uintptr_t address,
                                     std::uint64_t size) noexcept {
    const BineCoherenceOps* c = Coherence();
    const std::uint64_t global =
        (c && c->cpu_change_epoch) ? __atomic_load_n(c->cpu_change_epoch, __ATOMIC_ACQUIRE) : 0ull;
    if (GetMode() != Mode::On) {
        return stored == global;
    }
    if (stored & GlobalFlag) {
        return stored == (global | GlobalFlag);
    }
    return Covers(address, size) && Trapped(address, size) && stored == Digest(address, size);
}
} // namespace ChunkEpoch

namespace Timeline {
enum Event : std::uint32_t {
    GuestSubmit = 0,
    GuestSubmitDone = 1,
    GuestWaitBegin = 2,
    GuestWaitEnd = 3,
    DecodeBegin = 4,
    DecodeEnd = 5,
    PipeTask = 6,
    VulkanSubmit = 7,
    GpuDone = 8,
    FrameRetired = 9,
    DecoderIdleBegin = 10,
    DecoderIdleEnd = 11,
    RecorderIdleBegin = 12,
    RecorderIdleEnd = 13,
    FlipProcessed = 14,
};

inline void Note(Event event, std::uint64_t arg = 0, std::uint64_t arg2 = 0) noexcept {
    const BineTelemetryOps* t = Telemetry();
    if (!t || !t->timeline_enabled ||
        __atomic_load_n(t->timeline_enabled, __ATOMIC_RELAXED) == 0) {
        return;
    }
    if (t->timeline_note) {
        t->timeline_note(static_cast<std::uint32_t>(event), arg, arg2);
    }
}
} // namespace Timeline

namespace Stats {
inline void Add(std::uint32_t stat_id, std::uint64_t delta = 1, std::uint32_t index = 0) noexcept {
    const BineTelemetryOps* t = Telemetry();
    if (t && t->stats_add) {
        t->stats_add(stat_id, index, delta);
    }
}
inline void StoreU64(std::uint32_t stat_id, std::uint64_t val, std::uint32_t index = 0) noexcept {
    const BineTelemetryOps* t = Telemetry();
    if (t && t->stats_store_u64) {
        t->stats_store_u64(stat_id, index, val);
    }
}
[[nodiscard]] inline std::uint64_t LoadU64(std::uint32_t stat_id, std::uint32_t index = 0) noexcept {
    const BineTelemetryOps* t = Telemetry();
    return (t && t->stats_load_u64) ? t->stats_load_u64(stat_id, index) : 0ull;
}
inline void StoreI32(std::uint32_t stat_id, std::int32_t val) noexcept {
    const BineTelemetryOps* t = Telemetry();
    if (t && t->stats_store_i32) {
        t->stats_store_i32(stat_id, val);
    }
}
} // namespace Stats

namespace WriterCensus {
[[nodiscard]] inline bool Enabled() noexcept {
    const BineCoherenceOps* c = Coherence();
    return c && c->writer_census_enabled && c->writer_census_enabled() != 0;
}
inline void NoteObject(std::uint64_t address, std::uint64_t size) noexcept {
    const BineCoherenceOps* c = Coherence();
    if (c && c->writer_census_note_object) {
        c->writer_census_note_object(address, size);
    }
}
inline void Report() noexcept {
    const BineCoherenceOps* c = Coherence();
    if (c && c->writer_census_report) {
        c->writer_census_report();
    }
}
} // namespace WriterCensus

namespace SettingsHelpers {
inline constexpr int AspectAuto = 0;
inline constexpr int AspectCount = 6;
inline constexpr BineOutputSize OutputDefault{1920, 1080};
inline constexpr int UpscalerOff = 0;
inline constexpr int UpscalerFsr3 = 1;
inline constexpr int UpscalerFsr4 = 2;
inline constexpr int UpscalerFsr411 = 3;
inline constexpr int UpscalerTaa = 4;
inline constexpr int UpscalerDlss = 5;
inline constexpr int UpscalerFsr1 = 6;
inline constexpr int UpscalerFsrAmd = 7;
inline constexpr int UpscalerCount = 8;
inline constexpr int PresetCount = 5;
inline constexpr int TqAuto = 0;
inline constexpr int TqFull = 1;
inline constexpr int TqHalf = 2;
inline constexpr int TqQuarter = 3;
inline constexpr int TqCount = 4;
inline constexpr int AaAuto = 0;
inline constexpr int AaGame = 1;
inline constexpr int AaFxaa = 2;
inline constexpr int AaOff = 3;
inline constexpr int AaSmaa = 4;
inline constexpr int AaCount = 5;
inline constexpr int EffectCountMax = 16;

[[nodiscard]] inline BineOutputSize UnpackSize(std::uint32_t packed) noexcept {
    return {static_cast<std::int32_t>(packed & 0xFFFFu),
            static_cast<std::int32_t>(packed >> 16)};
}
[[nodiscard]] inline std::uint32_t PackSize(BineOutputSize s) noexcept {
    return (static_cast<std::uint32_t>(s.height) << 16) |
           (static_cast<std::uint32_t>(s.width) & 0xFFFFu);
}
[[nodiscard]] inline int EffectCount() noexcept {
    const BineSettingsOps* s = Settings();
    return (s && s->effect_count) ? s->effect_count() : 0;
}
} // namespace SettingsHelpers

namespace Sections {
enum Id : std::uint32_t {
    ADecode = 55,
    CParse = 56,
    CRegs = 57,
    CDispatch = 58,
};

struct Scope {
    std::uint32_t id;
    std::uint64_t start;
    explicit Scope(Id id_) noexcept : id{static_cast<std::uint32_t>(id_)}, start{0} {
        const auto* t = Telemetry();
        if (t && t->sections_enabled && t->sections_enabled() != 0 && t->sections_cycles &&
            id < t->sections_count) {
            start = __rdtsc();
        }
    }
    ~Scope() {
        if (start) {
            const auto* t = Telemetry();
            if (t && t->sections_cycles && id < t->sections_count) {
                __atomic_fetch_add(&t->sections_cycles[id], __rdtsc() - start, __ATOMIC_RELAXED);
            }
        }
    }
};
} // namespace Sections

struct GameVkProfScope {
    std::uint32_t bucket = 0;
    std::uint64_t start_ns = 0;
    [[nodiscard]] static std::uint64_t NowNs() noexcept {
        return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count());
    }
    explicit GameVkProfScope(BineVkProf::Bucket b) noexcept : bucket{std::uint32_t(b)} {
        const auto* ops = GameVk();
        if (ops != nullptr && ops->profile_enabled != nullptr && ops->profile_enabled() != 0) {
            start_ns = NowNs();
        }
    }
    ~GameVkProfScope() noexcept {
        const auto* ops = GameVk();
        if (start_ns != 0 && ops != nullptr && ops->note_prof_sample != nullptr) {
            const std::uint64_t end_ns = NowNs();
            ops->note_prof_sample(bucket, end_ns >= start_ns ? end_ns - start_ns : 0);
        }
    }
};

} // namespace BinePs4

#define BINE_PS4_SECTION_JOIN2(a, b) a##b
#define BINE_PS4_SECTION_JOIN(a, b) BINE_PS4_SECTION_JOIN2(a, b)
#define BINE_PS4_SECTION(id)                                                                       \
    ::BinePs4::Sections::Scope BINE_PS4_SECTION_JOIN(bine_ps4_section_scope_, __LINE__) {          \
        ::BinePs4::Sections::id                                                                    \
    }

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/chunk_epoch.h"
#include "bbport_affinity.h"
#include "shim/bb_env.h"
#include "bbport_write_log.h"
#include "bbport_frame_rate.h"
#include "bbport_game_menu.h"
#include "bbport_gnm_hooks.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/bbport_hot_consts.h"
#include "bbport_mod_lua.h"
// bbport: glue between the C loader and the vendored shadPS4 video core.
#include "bbport_overlay.h"
#include "bbport_guest_hooks.h"
#include "bbport_guest_code_hooks.h"
#include "bbport_settings.h"
#include "bbport_copy.h"
#include "shim/bbport_contributors.h"
#include "shim/bine_core_api_populate.h"
#include "shim/bine_host_bridge.h"
#include <sys/resource.h>
#include "bbport_free_check.h"
#include "bbport_toggles.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <csetjmp>
#include "common/polyfill_thread.h"
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <chrono>
#include <csignal>
#include <thread>
#include <vector>
#include <SDL3/SDL.h>
#include "../bbgpu.h"
#include "platform/kernel/event_queue.h"
#include "platform/ps4_core_api.h"
#include "platform/videoout/videoout.h"
#include "common/elf_info.h"
#include "common/game_profile_file.h"
#include "common/logging/log.h"
#include "common/rdtsc.h"
#include "platform/errors.h"
#include "platform/f16c_emulation.h"
#include "platform/sse4a_emulation.h"
#include "shader/core/shader_c_abi.h"
#include "core/libraries/libs.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "core/signals.h"
#include "sdl_window.h"
#include "render/rasterizer.h"
#include "render/driver_pcache.h"
#include "render/v2_vsharp_inplace.h"
#include "games/game_profile.h"
#include "shader/v2/host.h"

extern "C" {
void bbgpu_read_sample_start(); // memory/read_sample.cpp (Linux; BB_READ_SAMPLE)
typedef void (*RuntimeGpuRange)(uintptr_t address, uint64_t size);
#if defined(__GNUC__) && !defined(_WIN32)
#define BBGPU_WEAK __attribute__((weak))
#else
#define BBGPU_WEAK
#endif
// runtime_memory.c
BBGPU_WEAK int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
BBGPU_WEAK int runtime_memory_write_backing(uintptr_t address, const void* data, uint64_t size);
BBGPU_WEAK void runtime_memory_read_backing(uintptr_t address, void* data, uint64_t size);
BBGPU_WEAK uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size);
BBGPU_WEAK int runtime_memory_region(uintptr_t address, uintptr_t* start, uintptr_t* end, int* mapped);
BBGPU_WEAK int runtime_memory_vma_info(uintptr_t address, int* prot, int* type, uintptr_t* end);
BBGPU_WEAK int runtime_memory_direct_phys(uintptr_t address, uint64_t* phys, uintptr_t* end);
BBGPU_WEAK const uint64_t* runtime_memory_generation(void);
BBGPU_WEAK int runtime_memory_pool_fd(void);
BBGPU_WEAK void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write);
BBGPU_WEAK void runtime_memory_trap(uintptr_t address, uint64_t size, unsigned reason, int on);
BBGPU_WEAK unsigned runtime_memory_trap_reasons(uintptr_t address);
BBGPU_WEAK int runtime_memory_trap_covered(uintptr_t address, uint64_t size);
BBGPU_WEAK void runtime_memory_set_write_watch(uintptr_t address, uint64_t size, int watch);
BBGPU_WEAK void* runtime_memory_backing_pointer(uint64_t phys);
BBGPU_WEAK void runtime_memory_set_gpu_hooks(RuntimeGpuRange map, RuntimeGpuRange unmap,
                                             RuntimeGpuRange invalidate);
BBGPU_WEAK void runtime_memory_set_note_write_hook(RuntimeGpuRange note);
BBGPU_WEAK void runtime_memory_set_cpu_write_hook(RuntimeGpuRange hook);
BBGPU_WEAK void runtime_memory_set_chunk_bump_hook(RuntimeGpuRange hook);
BBGPU_WEAK void runtime_memory_set_guest_chunk_allocator(int (*alloc)(uint64_t phys, uint64_t size));
BBGPU_WEAK void runtime_memory_set_guest_chunk_whole(int whole);
BBGPU_WEAK void runtime_memory_set_guest_chunk_private(int (*import)(uint64_t phys, uint64_t size,
                                                                     void* pointer));
BBGPU_WEAK void runtime_memory_set_guest_chunk_free(void (*free_chunk)(uint64_t phys, uint64_t size));
BBGPU_WEAK void runtime_memory_set_guest_lazy(int lazy);
BBGPU_WEAK void runtime_memory_note_pinned(uint64_t phys, uint64_t size);
BBGPU_WEAK void runtime_memory_discard_direct(uint64_t phys, uint64_t size);
BBGPU_WEAK void runtime_memory_set_host_only_allocations(uint64_t mask);
BBGPU_WEAK void runtime_memory_trap_stats(uint64_t* wait_ns, uint64_t* apply_ns, uint64_t* calls,
                                          uint64_t* bytes);
// runtime_kernel.c / probe.c / runtime_file.c / runtime_pad.c / runtime_rewatch.c
BBGPU_WEAK uint64_t runtime_process_time_us(void);
BBGPU_WEAK uint64_t runtime_process_time_counter(void);
BBGPU_WEAK uint64_t runtime_tsc_frequency(void);
BBGPU_WEAK int32_t* runtime_errno(void);
BBGPU_WEAK void runtime_thread_attach_host(const char* name);
BBGPU_WEAK volatile int runtime_restarting;
BBGPU_WEAK void bb_fault_wait(const char* what);
BBGPU_WEAK void runtime_re_watch_write_now(uint64_t address);
BBGPU_WEAK void runtime_re_watch_report(void);
BBGPU_WEAK int runtime_file_host_path(const char* guest, char* out, size_t size);
BBGPU_WEAK int runtime_pad_prompt(const char* name, int prefer_mouse, char* label, int size);
BBGPU_WEAK unsigned runtime_pad_prompt_generation(void);
BBGPU_WEAK int runtime_pad_prompt_device(void);
BBGPU_WEAK int runtime_pad_mouse_look(void);
BBGPU_WEAK int runtime_pad_steam_only(void);
BBGPU_WEAK uint64_t runtime_heap_growths(void);
BBGPU_WEAK void runtime_sleep_stats(uint64_t* calls, uint64_t* ns);
BBGPU_WEAK void runtime_wait_report(double frames);
BBGPU_WEAK void* runtime_low_map(size_t size, int prot);
BBGPU_WEAK void runtime_restart(void);
BBGPU_WEAK void runtime_toypad_lights(uint32_t out[3]);
extern std::uint64_t runtime_disabled_optimizations;
extern std::uint64_t runtime_experiment_bits;
extern __thread sigjmp_buf* runtime_fault_recover;
// runtime_mods.c
BBGPU_WEAK int runtime_mods_count(void);
BBGPU_WEAK const char* runtime_mods_root(void);
BBGPU_WEAK const char* runtime_mods_folder(int index);
BBGPU_WEAK const char* runtime_mods_name(int index);
BBGPU_WEAK const char* runtime_mods_content_root(int index);
BBGPU_WEAK const char* runtime_mods_version(int index);
BBGPU_WEAK const char* runtime_mods_author(int index);
BBGPU_WEAK const char* runtime_mods_description(int index);
BBGPU_WEAK const char* runtime_mods_status(int index);
BBGPU_WEAK int runtime_mods_enabled(int index);
BBGPU_WEAK int runtime_mods_usable(int index);
BBGPU_WEAK int runtime_mods_locked(int index);
BBGPU_WEAK int runtime_mods_applied(int index);
BBGPU_WEAK int runtime_mods_movable(int index);
BBGPU_WEAK int runtime_mods_priority(int index);
BBGPU_WEAK int runtime_mods_files(int index);
BBGPU_WEAK int runtime_mods_set_enabled(int index, int enabled);
BBGPU_WEAK int runtime_mods_move(int index, int delta);
BBGPU_WEAK int runtime_mods_changed(void);
BBGPU_WEAK int runtime_mods_conflict_count(void);
BBGPU_WEAK int runtime_mods_conflict(int index, char* path, size_t path_size, char* loser,
                                     size_t loser_size, char* winner, size_t winner_size);
#undef BBGPU_WEAK
}

namespace {
using ToypadLightsFn = void (*)(std::uint32_t out[3]);
std::atomic<ToypadLightsFn> g_toypad_lights{nullptr};
void RegisterToypadLights(ToypadLightsFn fn) noexcept {
    g_toypad_lights.store(fn, std::memory_order_release);
}
} // namespace

namespace BbOverlay::detail {
void ToypadLights(std::uint32_t out[3]) noexcept {
    const ToypadLightsFn fn = g_toypad_lights.load(std::memory_order_acquire);
    if (fn) {
        fn(out);
    }
}
} // namespace BbOverlay::detail

Frontend::WindowSDL* g_window = nullptr;

namespace BbGnm { void RegisterLib(BinePs4::SymbolsResolver* sym); }
namespace BbAvPlayer { void RegisterLib(BinePs4::SymbolsResolver* sym); }

namespace {
struct Symbol {
    std::string nid, library, module;
    u64 address;
};
std::vector<Symbol> g_symbols;
u32 g_sdk_version;

class BbSymbolsResolver final : public BinePs4::SymbolsResolver {
public:
    void AddSymbol(const char* nid, const char* library, const char* module, u32, u64 address) override {
        g_symbols.push_back({nid, library, module, address});
    }
};
} // namespace

namespace Core {
void MemoryManager::SetRasterizer(Vulkan::Rasterizer* rasterizer_) {
    rasterizer = rasterizer_;
    BbMem::ChunkEpoch::Init(); // BB_CHUNK_COHERENCE: before the hooks, so no bump is missed
    BbHotConsts::Init();       // BB_HOT_CONSTS_CENSUS, before the first hook or binding
    // Existing guest mappings are replayed by the runtime when hooks are installed.
    runtime_memory_set_gpu_hooks(
        [](uintptr_t address, uint64_t size) {
            Memory::Instance()->GetRasterizer()->MapMemory(address, size);
        },
        [](uintptr_t address, uint64_t size) { Memory::Instance()->GetRasterizer()->UnmapMemory(address, size); },
        [](uintptr_t address, uint64_t size) {
            Memory::Instance()->GetRasterizer()->InvalidateMemory(address, size);
        });
    // bbport: data written into GPU memory by a path the GPU side hears of (file reads, the game's
    // resource loaders): invalidated, and an asset (it may keep a VRAM copy).
    runtime_memory_set_note_write_hook([](uintptr_t address, uint64_t size) {
        Memory::Instance()->GetRasterizer()->NoteAssetWrite(address, size);
    });
    // bbport: the game's libc copies (memcpy, memset, memmove) over pages the caches watch.
    runtime_memory_set_cpu_write_hook([](uintptr_t address, uint64_t size) {
        Memory::Instance()->GetRasterizer()->OnCpuWrite(address, size);
    });
}
void MemoryManager::InvalidateMemory(VAddr address, u64 size) {
    if (rasterizer) rasterizer->InvalidateMemory(address, size);
}
namespace {
// bbport: the mapped regions of recent lookups, per thread, valid for the mapping table generation
// they were read at. The GPU command and recording threads clamp and copy thousands of ranges a
// frame across several VMAs: an MRU + 16-entry ring keeps all active VMAs in L1.
constexpr unsigned kRegionCacheSlots = 16;
struct RegionCache {
    u64 generation = 1; // odd: invalid
    unsigned mru = 0;
    unsigned next = 0;
    struct Entry {
        uintptr_t start = 0, end = 0;
    } entries[kRegionCacheSlots]{};
};
thread_local RegionCache region_cache;

bool CachedMapped(VAddr address, u64 size) {
    static const uint64_t* const generation_ptr = runtime_memory_generation();
    const u64 generation = __atomic_load_n(generation_ptr, __ATOMIC_ACQUIRE);
    if (generation & 1) {
        return false; // being changed
    }
    auto& cache = region_cache;
    if (cache.generation == generation) {
        const auto& mru = cache.entries[cache.mru];
        if (mru.end != 0 && address >= mru.start && address + size <= mru.end) {
            return true;
        }
        for (unsigned i = 0; i < kRegionCacheSlots; ++i) {
            const auto& e = cache.entries[i];
            if (e.end != 0 && address >= e.start && address + size <= e.end) {
                cache.mru = i;
                return true;
            }
        }
    } else {
        cache.generation = generation;
        cache.mru = 0;
        cache.next = 0;
        for (auto& e : cache.entries) {
            e = {};
        }
    }
    uintptr_t start = 0, end = 0;
    int mapped = 0;
    if (!runtime_memory_region(address, &start, &end, &mapped) || !mapped) {
        return false;
    }
    const unsigned slot = cache.next++ % kRegionCacheSlots;
    cache.entries[slot] = {start, end};
    cache.mru = slot;
    return address + size <= end;
}
} // namespace

u64 MemoryManager::ClampRangeSize(VAddr virtual_addr, u64 size) {
    if (size && CachedMapped(virtual_addr, size)) {
        return size;
    }
    return runtime_memory_clamp(virtual_addr, size);
}
static void CopySparseSerial(VAddr source, u8* dest, u64 size) {
    // BB_READBACKS=2 protects GPU-written pages against reads: the copy threads and recorders
    // read through the backing view, as a read fault on them would wait for the GPU thread,
    // which waits for them.
    static const bool precise =
        EmulatorSettings.GetReadbacksMode() == GpuReadbacksMode::Precise;
    if (precise) {
        runtime_memory_read_backing(source, dest, size);
        return;
    }
    if (size && CachedMapped(source, size)) {
        std::memcpy(dest, reinterpret_cast<const void*>(source), size);
        return;
    }
    while (size) {
        uintptr_t start = 0, end = 0;
        int mapped = 0;
        if (!runtime_memory_region(source, &start, &end, &mapped)) {
            end = source + size;
        }
        const u64 n = std::min<u64>(size, end - source);
        if (mapped) std::memcpy(dest, reinterpret_cast<const void*>(source), n);
        else std::memset(dest, 0, n);
        source += n; dest += n; size -= n;
    }
}
const u8* MemoryManager::DirectRead(VAddr source, u64 size) {
    static const bool precise =
        EmulatorSettings.GetReadbacksMode() == GpuReadbacksMode::Precise;
    return !precise && size && CachedMapped(source, size) ? reinterpret_cast<const u8*>(source)
                                                          : nullptr;
}
void MemoryManager::CopySparseMemory(VAddr source, u8* dest, u64 size) {
    // bbport: large uploads (streaming) are split across the copy threads.
    constexpr u64 Chunk = 512 * 1024;
    if (size < 4 * Chunk || !BbCopy::Enabled()) {
        return CopySparseSerial(source, dest, size);
    }
    BbCopy::ParallelFor((size + Chunk - 1) / Chunk, [&](std::size_t i) {
        const u64 offset = i * Chunk;
        CopySparseSerial(source + offset, dest + offset, std::min(Chunk, size - offset));
    });
}
void MemoryManager::ReadBacking(VAddr address, void* data, u64 size) {
    runtime_memory_read_backing(address, data, size);
}
bool MemoryManager::TryWriteBacking(void* address, const void* data, u64 size) {
    BbWriteLog::Note(reinterpret_cast<uintptr_t>(address), data, size, BbWriteLog::Backing);
    return runtime_memory_write_backing(reinterpret_cast<uintptr_t>(address), data, size) != 0;
}
void AddressSpace::Protect(VAddr virtual_addr, u64 size, MemoryPermission perms) {
    BbStats::Timer timer{BbStats::t_protect};
    const u64 pages = (size + 4095) / 4096;
    BbStats::protect_calls.fetch_add(1, std::memory_order_relaxed);
    BbStats::protect_pages.fetch_add(pages, std::memory_order_relaxed);
    if (!True(perms & MemoryPermission::Write)) {
        BbStats::protect_revoke_calls.fetch_add(1, std::memory_order_relaxed);
        BbStats::protect_revoke_pages.fetch_add(pages, std::memory_order_relaxed);
    }
    runtime_memory_gpu_protect(virtual_addr, size, True(perms & MemoryPermission::Read),
                               True(perms & MemoryPermission::Write));
}
} // namespace Core

// Kernel services the vendored libraries call directly.
namespace Libraries::Kernel {
u64 PS4_SYSV_ABI sceKernelGetTscFrequency() { return runtime_tsc_frequency(); }
u64 PS4_SYSV_ABI sceKernelReadTsc() { return Common::FencedRDTSC(); }
u64 PS4_SYSV_ABI sceKernelGetProcessTime() { return runtime_process_time_us(); }
u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounter() { return runtime_process_time_counter(); }
u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounterFrequency() { return 1'000'000'000; }
s32 PS4_SYSV_ABI sceKernelIsNeoMode() { return 0; } // base PS4
s32 PS4_SYSV_ABI sceKernelGetCompiledSdkVersion(s32* ver) {
    if (!ver) return BbErr::KernelInvalid;
    *ver = s32(g_sdk_version);
    return BbErr::Ok;
}
s32 PS4_SYSV_ABI sceKernelUsleep(u32 microseconds) {
    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
    return BbErr::Ok;
}
} // namespace Libraries::Kernel

namespace {
// SDL video must be driven from one thread: the window lives on its own host thread.
std::thread g_window_thread;
std::mutex g_window_mutex;
std::condition_variable g_window_cv;
bool g_window_ready;
} // namespace

#if defined(BB_PGO_GENERATE) && defined(BB_PGO_CLANG)
extern "C" int __llvm_profile_write_file(void);
// Clang's instrumented build (Windows): the counts so far rewritten every 30 s (one file, not
// summed: no reset), as the game may end through _exit.
static void StartProfileWriter() {
    std::thread([] {
        Common::SetCurrentThreadName("bb:pgo");
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            __llvm_profile_write_file();
            std::printf("PGO: profile written\n");
        }
    }).detach();
}
#elif defined(BB_PGO_GENERATE)
extern "C" void __gcov_dump(void);
// The benchmark stops the process with SIGTERM. Let the window thread handle the write:
// libgcov does file I/O, and the normal shutdown calls _Exit without running destructors.
static std::atomic<bool> g_pgo_stop_requested{false};
static_assert(decltype(g_pgo_stop_requested)::is_always_lock_free);

static void StartProfileWriter() {
    if (std::signal(SIGTERM, [](int) {
            g_pgo_stop_requested.store(true, std::memory_order_relaxed);
        }) == SIG_ERR) {
        std::perror("PGO: SIGTERM handler");
    }
}
#endif

static void SyncGameHintsToBridge(const char* title_id = nullptr) {
    BineGameHints hints{};
    Game::FillGameHints(hints, title_id);
    BineHost::RegisterGameHints(&hints);
    BinePs4::RegisterFrontendTables(nullptr, BineHost::GameHints(), nullptr, nullptr);
}

static void SelectGameProfileBridge(const char* serial) {
    Game::Select(serial);
    SyncGameHintsToBridge(serial);
}

static void RegisterMonolithicBridge() {
    BineGuestMemoryOps mem{};
    bine_guest_memory_ops_init(&mem);
    mem.is_mapped = +[](uint64_t addr, uint64_t size) -> int {
        return runtime_memory_is_mapped ? runtime_memory_is_mapped(uintptr_t(addr), size) : 0;
    };
    mem.vma_info = +[](uint64_t addr, int32_t* out_prot, int32_t* out_type, uint64_t* out_end) -> int {
        if (!runtime_memory_vma_info) return 0;
        int prot = 0, type = 0;
        uintptr_t end = 0;
        const int rc = runtime_memory_vma_info(uintptr_t(addr), &prot, &type, &end);
        if (out_prot) *out_prot = int32_t(prot);
        if (out_type) *out_type = int32_t(type);
        if (out_end) *out_end = uint64_t(end);
        return rc;
    };
    mem.region_info = +[](uint64_t addr, uint64_t* out_start, uint64_t* out_end,
                          int32_t* out_mapped) -> int {
        if (!runtime_memory_region) return 0;
        uintptr_t start = 0, end = 0;
        int mapped = 0;
        const int rc = runtime_memory_region(uintptr_t(addr), &start, &end, &mapped);
        if (out_start) *out_start = uint64_t(start);
        if (out_end) *out_end = uint64_t(end);
        if (out_mapped) *out_mapped = int32_t(mapped);
        return rc;
    };
    mem.direct_phys = +[](uint64_t addr, uint64_t* out_phys, uint64_t* out_end) -> int {
        if (!runtime_memory_direct_phys) return 0;
        uint64_t phys = 0;
        uintptr_t end = 0;
        const int rc = runtime_memory_direct_phys(uintptr_t(addr), &phys, &end);
        if (out_phys) *out_phys = phys;
        if (out_end) *out_end = uint64_t(end);
        return rc;
    };
    mem.memory_generation = +[]() -> const uint64_t* {
        static const uint64_t zero = 0;
        return runtime_memory_generation ? runtime_memory_generation() : &zero;
    };
    mem.pool_fd = +[]() -> int {
        return runtime_memory_pool_fd ? runtime_memory_pool_fd() : -1;
    };
    mem.set_trap = +[](uint64_t addr, uint64_t size, uint32_t reason, int32_t enable) {
        if (runtime_memory_trap) {
            BbMem::ChunkEpoch::BeginTrapChange();
            runtime_memory_trap(uintptr_t(addr), size, unsigned(reason), int(enable));
            BbMem::ChunkEpoch::EndTrapChange();
        }
    };
    mem.trap_reasons = +[](uint64_t addr) -> uint32_t {
        return runtime_memory_trap_reasons
                   ? uint32_t(runtime_memory_trap_reasons(uintptr_t(addr)))
                   : 0u;
    };
    mem.trap_covered = +[](uint64_t addr, uint64_t size) -> int {
        return runtime_memory_trap_covered ? runtime_memory_trap_covered(uintptr_t(addr), size) : 0;
    };
    mem.fault_recover_slot = +[]() -> void** {
        return reinterpret_cast<void**>(&runtime_fault_recover);
    };
    mem.tsc_frequency = +[]() -> uint64_t {
        return runtime_tsc_frequency ? runtime_tsc_frequency() : 1000000000ull;
    };
    mem.read_guest = +[](uint64_t addr, void* out_data, uint64_t size) -> int {
        if (!runtime_memory_is_mapped || !runtime_memory_is_mapped(uintptr_t(addr), size)) return 0;
        std::memcpy(out_data, reinterpret_cast<const void*>(uintptr_t(addr)), size_t(size));
        return 1;
    };
    mem.write_guest = +[](uint64_t addr, const void* data, uint64_t size) -> int {
        if (!runtime_memory_is_mapped || !runtime_memory_is_mapped(uintptr_t(addr), size)) return 0;
        std::memcpy(reinterpret_cast<void*>(uintptr_t(addr)), data, size_t(size));
        return 1;
    };
    mem.clamp_range = +[](uint64_t addr, uint64_t size) -> uint64_t {
        return runtime_memory_clamp ? runtime_memory_clamp(uintptr_t(addr), size) : 0;
    };
    mem.read_backing = runtime_memory_read_backing
                           ? +[](uint64_t addr, void* out_data, uint64_t size) {
                                 runtime_memory_read_backing(uintptr_t(addr), out_data, size);
                             }
                           : nullptr;
    mem.write_backing = +[](uint64_t addr, const void* data, uint64_t size) -> int {
        return runtime_memory_write_backing
                   ? runtime_memory_write_backing(uintptr_t(addr), data, size)
                   : 0;
    };
    mem.backing_pointer = +[](uint64_t phys) -> void* {
        return runtime_memory_backing_pointer ? runtime_memory_backing_pointer(phys) : nullptr;
    };
    mem.gpu_protect = +[](uint64_t addr, uint64_t size, int32_t read, int32_t write) {
        if (runtime_memory_gpu_protect) {
            runtime_memory_gpu_protect(uintptr_t(addr), size, int(read), int(write));
        }
    };
    mem.set_write_watch = +[](uint64_t addr, uint64_t size, int32_t watch) {
        if (runtime_memory_set_write_watch) {
            runtime_memory_set_write_watch(uintptr_t(addr), size, int(watch));
        }
    };
    mem.set_gpu_hooks = +[](BineGuestRangeCallback map, BineGuestRangeCallback unmap,
                            BineGuestRangeCallback invalidate) {
        if (runtime_memory_set_gpu_hooks) {
            runtime_memory_set_gpu_hooks(reinterpret_cast<RuntimeGpuRange>(map),
                                         reinterpret_cast<RuntimeGpuRange>(unmap),
                                         reinterpret_cast<RuntimeGpuRange>(invalidate));
        }
    };
    mem.set_note_write_hook = +[](BineGuestRangeCallback note) {
        if (runtime_memory_set_note_write_hook) {
            runtime_memory_set_note_write_hook(reinterpret_cast<RuntimeGpuRange>(note));
        }
    };
    mem.set_cpu_write_hook = +[](BineGuestRangeCallback hook) {
        if (runtime_memory_set_cpu_write_hook) {
            runtime_memory_set_cpu_write_hook(reinterpret_cast<RuntimeGpuRange>(hook));
        }
    };
    mem.set_chunk_bump_hook = +[](BineGuestRangeCallback hook) {
        if (runtime_memory_set_chunk_bump_hook) {
            runtime_memory_set_chunk_bump_hook(reinterpret_cast<RuntimeGpuRange>(hook));
        }
    };
    mem.set_guest_chunk_allocator = +[](BineGuestChunkAllocCallback alloc) {
        if (runtime_memory_set_guest_chunk_allocator) runtime_memory_set_guest_chunk_allocator(alloc);
    };
    mem.set_guest_chunk_whole = +[](int32_t whole) {
        if (runtime_memory_set_guest_chunk_whole) runtime_memory_set_guest_chunk_whole(int(whole));
    };
    mem.set_guest_chunk_private = +[](BineGuestChunkImportCallback import_fn) {
        if (runtime_memory_set_guest_chunk_private) runtime_memory_set_guest_chunk_private(import_fn);
    };
    mem.set_guest_chunk_free = +[](BineGuestRangeCallback free_chunk) {
        if (runtime_memory_set_guest_chunk_free) runtime_memory_set_guest_chunk_free(free_chunk);
    };
    mem.set_guest_lazy = +[](int32_t lazy) {
        if (runtime_memory_set_guest_lazy) runtime_memory_set_guest_lazy(int(lazy));
    };
    mem.note_pinned = +[](uint64_t phys, uint64_t size) {
        if (runtime_memory_note_pinned) runtime_memory_note_pinned(phys, size);
    };
    mem.discard_direct = +[](uint64_t phys, uint64_t size) {
        if (runtime_memory_discard_direct) runtime_memory_discard_direct(phys, size);
    };
    mem.set_host_only_allocations = +[](uint64_t mask) {
        if (runtime_memory_set_host_only_allocations) runtime_memory_set_host_only_allocations(mask);
    };
    BineHost::RegisterGuestMemory(&mem);

    BineModHostOps mods{};
    bine_mod_host_ops_init(&mods);
    mods.mods_root = runtime_mods_root;
    mods.mods_count = runtime_mods_count;
    mods.mods_folder = runtime_mods_folder;
    mods.mods_name = runtime_mods_name;
    mods.mods_content_root = runtime_mods_content_root;
    mods.mods_version = runtime_mods_version;
    mods.mods_author = runtime_mods_author;
    mods.mods_description = runtime_mods_description;
    mods.mods_status = runtime_mods_status;
    mods.mods_enabled = runtime_mods_enabled;
    mods.mods_usable = runtime_mods_usable;
    mods.mods_locked = runtime_mods_locked;
    mods.mods_applied = runtime_mods_applied;
    mods.mods_movable = runtime_mods_movable;
    mods.mods_priority = runtime_mods_priority;
    mods.mods_files = runtime_mods_files;
    mods.mods_set_enabled = runtime_mods_set_enabled;
    mods.mods_move = runtime_mods_move;
    mods.mods_changed = runtime_mods_changed;
    mods.mods_conflict_count = runtime_mods_conflict_count;
    mods.mods_conflict = runtime_mods_conflict;
    mods.resolve_shader_alias = +[](const char* alias, const char* stage,
                                    uint64_t* out_hash) -> int {
        if (!alias || !out_hash) return 0;
        std::uint64_t h = 0;
        if (!BineKnowledge::ResolveShaderAlias(alias, stage ? stage : "", h)) return 0;
        *out_hash = h;
        return 1;
    };
    BineHost::RegisterModHost(&mods);

    BineRuntimeServices svc{};
    bine_runtime_services_init(&svc);
    svc.process_time_us = runtime_process_time_us;
    svc.process_time_counter = runtime_process_time_counter;
    svc.guest_errno_ptr = runtime_errno;
    svc.thread_attach_host = runtime_thread_attach_host;
    svc.restarting_ptr = +[]() -> const volatile int32_t* {
        if (!&runtime_restarting) return nullptr;
        static_assert(sizeof(runtime_restarting) == sizeof(int32_t));
        return reinterpret_cast<const volatile int32_t*>(&runtime_restarting);
    };
    svc.fault_wait = bb_fault_wait;
    svc.rewatch_write_now = runtime_re_watch_write_now;
    svc.rewatch_report = runtime_re_watch_report;
    svc.file_host_path = runtime_file_host_path;
    svc.pad_prompt = runtime_pad_prompt;
    svc.pad_prompt_generation = +[]() -> uint32_t {
        return runtime_pad_prompt_generation ? uint32_t(runtime_pad_prompt_generation()) : 0u;
    };
    svc.pad_prompt_device = runtime_pad_prompt_device;
    svc.pad_mouse_look = runtime_pad_mouse_look;
    svc.pad_steam_only = runtime_pad_steam_only;
    svc.heap_growths = runtime_heap_growths;
    svc.sleep_stats = runtime_sleep_stats;
    svc.trap_stats = runtime_memory_trap_stats;
    svc.wait_report = runtime_wait_report;
    svc.disabled_optimizations_ptr = +[]() -> const uint64_t* {
        return &runtime_disabled_optimizations;
    };
    svc.experiment_bits_ptr = +[]() -> const uint64_t* {
        return &runtime_experiment_bits;
    };
    svc.low_map = runtime_low_map;
    svc.restart = runtime_restart;
    RegisterToypadLights(runtime_toypad_lights);
    BineHost::RegisterRuntimeServices(&svc);
    BineHost::RegisterGameProfileSelector(SelectGameProfileBridge);
    SyncGameHintsToBridge();
    BinePs4::RegisterFrontendTables(BineHost::GuestMemory(), BineHost::GameHints(),
                                    BineHost::ModHost(), BineHost::RuntimeServices());

    static BineHostSystemOps g_mono_sys_ops{};
    bine_host_system_ops_init(&g_mono_sys_ops);
    g_mono_sys_ops.get_user_cache_dir = +[]() -> const char* {
        static thread_local std::string dir;
        dir = Common::FS::GetUserPath(Common::FS::PathType::CacheDir).string();
        return dir.c_str();
    };
    g_mono_sys_ops.get_game_serial = +[]() -> const char* {
        static thread_local std::string serial;
        serial = Common::ElfInfo::Instance().GameSerial();
        return serial.c_str();
    };
    g_mono_sys_ops.get_psf_flags = +[]() -> uint32_t {
        return Common::ElfInfo::Instance().GetPSFAttributes().support_hdr
                   ? BINE_PSF_FLAG_SUPPORT_HDR
                   : 0u;
    };
    g_mono_sys_ops.get_vblank_frequency = +[]() -> uint32_t {
        return EmulatorSettings.GetVblankFrequency();
    };
    g_mono_sys_ops.get_frame_limit = +[]() -> uint32_t {
        return EmulatorSettings.GetFrameLimit();
    };
    g_mono_sys_ops.get_internal_width = +[]() -> uint32_t {
        return EmulatorSettings.GetInternalScreenWidth();
    };
    g_mono_sys_ops.get_internal_height = +[]() -> uint32_t {
        return EmulatorSettings.GetInternalScreenHeight();
    };
    g_mono_sys_ops.get_emulator_flags = +[]() -> uint32_t {
        uint32_t f = 0;
        if (EmulatorSettings.IsUncappedVblank()) f |= BINE_EMU_FLAG_UNCAPPED_VBLANK;
        if (EmulatorSettings.IsVkGuestMarkersEnabled()) f |= BINE_EMU_FLAG_VK_GUEST_MARKERS;
        if (EmulatorSettings.IsCopyGpuBuffers()) f |= BINE_EMU_FLAG_COPY_GPU_BUFFERS;
        return f;
    };
    g_mono_sys_ops.load_knowledge = +[](const char* serial, const char* profile_name) {
        if (!serial && !profile_name) {
            BineKnowledge::ResetKnowledge();
        } else {
            BineKnowledge::LoadKnowledge(serial, profile_name);
        }
    };
    g_mono_sys_ops.resolve_shader_alias = +[](const char* alias, const char* stage,
                                                uint64_t* out_hash) -> int {
        if (!alias || !out_hash) return 0;
        std::uint64_t h = 0;
        if (!BineKnowledge::ResolveShaderAlias(alias, stage ? stage : "", h)) return 0;
        *out_hash = h;
        return 1;
    };
    g_mono_sys_ops.register_av_handler = +[](BineAccessViolationCallbackFn fn, uint32_t priority) {
        if (!fn) return;
        static BineAccessViolationCallbackFn g_av_cb[4]{};
        using AvFn = bool (*)(void*, void*);
        static const AvFn g_trampolines[4]{
            [](void* ctx, void* addr) { return g_av_cb[0](ctx, addr) != 0; },
            [](void* ctx, void* addr) { return g_av_cb[1](ctx, addr) != 0; },
            [](void* ctx, void* addr) { return g_av_cb[2](ctx, addr) != 0; },
            [](void* ctx, void* addr) { return g_av_cb[3](ctx, addr) != 0; },
        };
        for (std::size_t i = 0; i < 4; ++i) {
            if (g_av_cb[i] == fn) return;
            if (g_av_cb[i] == nullptr) {
                g_av_cb[i] = fn;
                Core::Signals::Instance()->RegisterAccessViolationHandler(g_trampolines[i],
                                                                          priority);
                return;
            }
        }
    };
    g_mono_sys_ops.invalidate_gpu_memory = +[](uint64_t address, uint64_t size) {
        if (auto* mem = Core::Memory::Instance()) {
            mem->InvalidateMemory(static_cast<VAddr>(address), size);
        }
    };
    g_mono_sys_ops.try_write_backing = +[](uint64_t address, const void* data,
                                           uint64_t size) -> int {
        auto* mem = Core::Memory::Instance();
        return (mem && mem->TryWriteBacking(reinterpret_cast<void*>(uintptr_t(address)), data,
                                            size))
                   ? 1
                   : 0;
    };
    g_mono_sys_ops.copy_sparse_memory = +[](uint64_t address, void* data, uint64_t size) -> int {
        auto* mem = Core::Memory::Instance();
        if (!mem) return 0;
        mem->CopySparseMemory(address, static_cast<u8*>(data), size);
        return 1;
    };

    static BineCoreApi g_mono_core_api{};
    bine_core_api_init(&g_mono_core_api);
    g_mono_core_api.env_ops = bb_env_bine_ops();
    g_mono_core_api.system_ops = &g_mono_sys_ops;
    g_mono_core_api.shader_core_api = bine_shader_core_get_api();
    g_mono_core_api.spirv_header_magic = BbContributors::SpirvHeaderMagic();
    g_mono_core_api.pm4_type3_base = BbContributors::Pm4Type3Base();
    g_mono_core_api.orbis_vaddr_mask = BbContributors::OrbisVAddrMask();
    BineHost::PopulateCoreApiTables(g_mono_core_api);
    BineHost::RegisterCoreApi(&g_mono_core_api);
    BinePs4::SetCoreApi(&g_mono_core_api);

    static BineFrontendUiHooks g_mono_ui_hooks{};
    bine_frontend_ui_hooks_init(&g_mono_ui_hooks);
    g_mono_ui_hooks.note_gpu_write = +[](uint64_t address, uint64_t size, uint32_t tid,
                                           uint32_t source) {
        BbFreeCheck::NoteGpuWrite(address, size, tid, static_cast<BbFreeCheck::Source>(source));
    };
    g_mono_ui_hooks.note_mirror_copy = +[](uint64_t address, uint64_t size) {
        BbWriteLog::NoteMirrorCopy(address, size);
    };
    g_mono_ui_hooks.apply_game_effects = +[]() { BbGuestHooks::ApplyGameEffects(); };
    g_mono_ui_hooks.frame_rate_limit = +[]() -> int32_t { return BbFrameRate::Limit(); };
    g_mono_ui_hooks.frame_rate_set_limit = +[](int32_t fps) { BbFrameRate::SetLimit(fps); };
    g_mono_ui_hooks.install_guest_code_hook =
        +[](uint64_t address, const uint8_t* expected_bytes, size_t expected_len, uint64_t tag,
            void* hook_fn, size_t skip_bytes) -> int32_t {
        static_assert(offsetof(Core::GuestRegisterSnapshot, rcx) == 16 &&
                      offsetof(Core::GuestRegisterSnapshot, rdx) == 24 &&
                      offsetof(Core::GuestRegisterSnapshot, rsi) == 32 &&
                      offsetof(Core::GuestRegisterSnapshot, rdi) == 40 &&
                      offsetof(Core::GuestRegisterSnapshot, r8) == 64 &&
                      offsetof(Core::GuestRegisterSnapshot, r9) == 72);
        if (!expected_bytes || !hook_fn) return 0;
        return Core::InstallGuestCodeHook(
                   reinterpret_cast<void*>(uintptr_t(address)),
                   std::span<const std::uint8_t>(expected_bytes, expected_len), tag,
                   reinterpret_cast<Core::GuestCodeHook>(hook_fn), nullptr, skip_bytes)
                   ? 1
                   : 0;
    };
    BineHost::RegisterFrontendUiHooks(&g_mono_ui_hooks);
    BinePs4::RegisterFrontendUiHooks(&g_mono_ui_hooks);
}

static void RegisterShaderHostCallbacks() {
    GcnV2::ShaderHostCallbacks callbacks{};
    callbacks.defer_lane_select = []() -> bool { return Game::V2DeferLaneSelect(); };
    callbacks.lane_regions = []() -> bool { return Game::V2LaneRegions(); };
    callbacks.access_words = []() -> bool { return Game::V2AccessWords(); };
    callbacks.export_f16_direct = []() -> bool { return Game::V2ExportF16Direct(); };
    callbacks.allow_image_mods = []() -> bool {
        static const bool enabled = !bb_env_off("BB_V2_IMAGE_MODS");
        return enabled;
    };
    callbacks.defer_stats = []() -> bool {
        static const bool enabled = bb_env_on("BB_V2_DEFER_STATS") != 0;
        return enabled;
    };
    callbacks.enumerate_mod_folders = [](std::vector<std::string>& folders) -> bool {
        if (runtime_mods_count == nullptr || runtime_mods_root == nullptr ||
            runtime_mods_enabled == nullptr || runtime_mods_folder == nullptr) {
            return false;
        }
        const int count = runtime_mods_count();
        for (int i = 0; i < count; ++i) {
            const bool locked = runtime_mods_locked != nullptr && runtime_mods_locked(i) != 0;
            if (!locked && (runtime_mods_usable ? !runtime_mods_usable(i)
                                                : !runtime_mods_enabled(i))) {
                continue;
            }
            const char* folder = runtime_mods_folder(i);
            if (folder != nullptr) {
                folders.push_back((std::filesystem::path{runtime_mods_root()} / folder).string());
            }
        }
        return true;
    };
    callbacks.resolve_shader_alias = [](std::string_view alias, std::string_view stage,
                                        u64& hash) -> bool {
        return BineKnowledge::ResolveShaderAlias(alias, stage, hash);
    };
    GcnV2::SetShaderHostCallbacks(callbacks);
}

static const bool g_shader_host_callbacks_registered = [] {
    RegisterMonolithicBridge();
    RegisterShaderHostCallbacks();
    return true;
}();

/// The window's events until it closes (the window's thread on Linux; bb-probe's main thread on
/// macOS), then the process ends.
extern "C" void bbgpu_window_loop(void) {
    while (g_window->PollEvents()) {
#if defined(BB_PGO_GENERATE) && !defined(BB_PGO_CLANG)
        if (g_pgo_stop_requested.load(std::memory_order_relaxed)) {
            break;
        }
#endif
        SDL_Delay(2);
    }
#if defined(BB_PGO_GENERATE) && !defined(BB_PGO_CLANG)
    __gcov_dump();
    std::puts("PGO: profile written");
#endif
    LOG_INFO(Frontend, "Window closed by user");
    // _Exit runs no destructors: the driver's pipeline cache is saved here.
    Vulkan::DriverPcache::SaveOnExit();
    Vulkan::VsharpInPlace::Report(true);
    std::fflush(stdout);
    std::_Exit(0);
}

extern "C" int bbgpu_init(const BbGpuConfig* config) {
    RegisterMonolithicBridge();
    RegisterShaderHostCallbacks();
    BbSettings::Load();
    // The user folder is part of the game profile search (profiles/<game>.toml): set it and select
    // the game profile BEFORE `BbAffinity::Start()` so CPU core pinning sees `BB_GAME_VK_DIRECT`.
    if (config->user_dir) setenv("BB_GPU_USER_DIR", config->user_dir, 0);
    // What the translator knows about this game (games/), before anything asks for it.
    SelectGameProfileBridge(config->serial);
    BbAffinity::Start();
    // Its direct memory allocations the GPU never uses stay host memory (BB_HOST_ONLY_DEFAULT=0: none).
    if (const Game::Profile* game = Game::Active()) {
        if (!bb_env_off("BB_HOST_ONLY_DEFAULT") && game->host_only_allocations) {
            runtime_memory_set_host_only_allocations(game->host_only_allocations);
        }
    }
#ifndef _WIN32
    bbgpu_read_sample_start(); // BB_READ_SAMPLE (diagnostics)
#endif
#ifdef BB_PGO_GENERATE
    StartProfileWriter();
#endif
    g_sdk_version = config->sdk_version;
    if (config->user_dir) setenv("BB_GPU_USER_DIR", config->user_dir, 0);
    Common::ElfInfo::Instance().Set(config->serial ? config->serial : "UNKNOWN",
                                    config->title ? config->title : "", config->sdk_version,
                                    config->psf_attributes);
    const std::string title = config->title ? config->title : "Bloodborne";
    const s32 width = config->width, height = config->height;
#ifdef __APPLE__
    // Cocoa needs the main thread for windows and their events: the caller (bb-probe's main
    // thread) creates the window here and pumps its events later (bbgpu_window_loop), while the
    // game runs on a thread of its own.
    g_window = new Frontend::WindowSDL(width, height, title.c_str());
#else
    g_window_thread = std::thread([title, width, height] {
        Common::SetCurrentThreadName("bb:window");
        auto* window = new Frontend::WindowSDL(width, height, title.c_str());
        {
            std::scoped_lock lock{g_window_mutex};
            g_window = window;
            g_window_ready = true;
        }
        g_window_cv.notify_all();
        bbgpu_window_loop();
    });
    g_window_thread.detach();
    {
        std::unique_lock lock{g_window_mutex};
        g_window_cv.wait(lock, [] { return g_window_ready; });
    }
#endif
    BbSymbolsResolver resolver;
    // GnmDriver creates the presenter that the VideoOut present thread uses.
    BbGnm::RegisterLib(&resolver);
    BbVideoOut::RegisterLib(&resolver);
    return 0;
}

extern "C" void bbgpu_register_kernel(void) {
    BbSymbolsResolver resolver;
    BbKernel::RegisterEventQueue(&resolver);
    BbAvPlayer::RegisterLib(&resolver);
}

extern "C" uintptr_t bbgpu_resolve(const char* scoped_nid) {
    const char* hash = std::strchr(scoped_nid, '#');
    const size_t length = hash ? size_t(hash - scoped_nid) : std::strlen(scoped_nid);
    for (const auto& symbol : g_symbols) {
        if (symbol.nid.size() == length && !std::memcmp(symbol.nid.data(), scoped_nid, length)) {
            return uintptr_t(symbol.address);
        }
    }
    return 0;
}

extern "C" int bbgpu_handle_fault(void* ucontext, void* address) {
    // BB_LABEL_TRAP (diagnostic): its read-only label pages first. Not passed on to GPU page
    // tracking (a write fault drains the draw pipe: thousands a second would change the timing
    // under test); label pages are not expected to be GPU-tracked.
    if (BbFreeCheck::OnTrapFault(ucontext, reinterpret_cast<std::uint64_t>(address))) {
        return 1;
    }
    if (Core::Signals::Instance()->DispatchAccessViolation(ucontext, address)) {
        return 1;
    }
    return BbFreeCheck::OnStaleTrapFault(reinterpret_cast<std::uint64_t>(address)) ? 1 : 0;
}

extern "C" void bbgpu_gnm_imports(const char* names, uint64_t stride, uint64_t count) {
    BbGnmLib::SetImportedNames(names, stride, count);
}

extern "C" void bbgpu_patch_image(unsigned char* image, uint64_t size) {
    bbgpu_patch_image_ranges(image, size, nullptr, 0, 0);
}

extern "C" void bbgpu_patch_image_ranges(unsigned char* image, uint64_t size,
                                         const BbGpuImageRange* ranges, uint64_t range_count,
                                         uint32_t sdk_version) {
    static_assert(sizeof(BbGpuImageRange) == sizeof(BbGnmLib::ImageRange));
    static_assert(offsetof(BbGpuImageRange, address) == offsetof(BbGnmLib::ImageRange, address));
    static_assert(offsetof(BbGpuImageRange, size) == offsetof(BbGnmLib::ImageRange, size));
    const auto* gnm_ranges = reinterpret_cast<const BbGnmLib::ImageRange*>(ranges);
    BbGnmLib::PatchImage(image, size, sdk_version, gnm_ranges, range_count);
    BbGnmHooks::PatchImage(image, size, sdk_version);
    BbGameMenu::PatchImage(image, size);
    BbFrameRate::PatchImage(image, size);
    BbModLua::PatchImage(image, size);
}

extern "C" int bbgpu_handle_illegal_instruction(void* ucontext) {
    return Platform::HandleSse4aIllegalInstruction(ucontext) ? 1 : 0;
}

extern "C" void bbgpu_patch_sse4a(unsigned char* code, uint64_t size) {
    Platform::InstallSse4aSites(code, size);
    Platform::PatchSse4aSites(code, size);
}

extern "C" void bbgpu_sse4a_report(void) {
    Platform::ReportSse4aStats();
}

extern "C" uint64_t bbgpu_patch_f16c(unsigned char* code, uint64_t size, uint64_t* installed,
                                     uint64_t* unhookable) {
    const Platform::F16cPatchResult result = Platform::PatchF16cSites(code, size);
    if (installed) {
        *installed = result.installed;
    }
    if (unhookable) {
        *unhookable = result.unhookable;
    }
    return result.sites;
}

extern "C" void bbgpu_f16c_report(void) {
    Platform::ReportF16cStats();
}

extern "C" unsigned bbgpu_symbol_count(void) {
    return unsigned(g_symbols.size());
}

namespace Libraries::Kernel {
int* PS4_SYSV_ABI __Error() {
    return runtime_errno();
}
} // namespace Libraries::Kernel

extern "C" int bbgpu_overlay_captures_input(void) {
    return BbOverlay::CapturesInput() ? 1 : 0;
}

extern "C" void bbgpu_mouse_take(double* dx, double* dy, int* wheel_up, int* wheel_down) {
    double x = 0, y = 0;
    int up = 0, down = 0;
    if (g_window) {
        g_window->TakeMouse(x, y, up, down);
    }
    *dx = x;
    *dy = y;
    *wheel_up = up;
    *wheel_down = down;
}

extern "C" int bbgpu_mouse_captured(void) {
    return g_window && g_window->MouseCaptured() ? 1 : 0;
}

extern "C" void bbgpu_mouse_capture(void) {
    if (g_window) {
        g_window->RequestMouseCapture();
    }
}

extern "C" uint64_t bbgpu_camera_state(void) {
    return BbGuestHooks::CameraState();
}

extern "C" int bbgpu_free_camera(void) {
    return BbGuestHooks::FreeCameraActive() ? 1 : 0;
}

extern "C" int bbgpu_camera_look(float yaw, float pitch) {
    if (!BbGuestHooks::CameraLookAvailable()) {
        return 0;
    }
    return BbGuestHooks::CameraLookAdd(pitch, yaw) ? 1 : 0;
}

extern "C" void bbgpu_mouse_look_enable(int enabled) {
    Frontend::WindowSDL::EnableMouseLook(enabled != 0);
}

extern "C" int bbgpu_text_input_begin(const char* initial, const char* prompt) {
    if (!g_window) return 0;
    g_window->BeginTextInput(initial ? initial : "", prompt ? prompt : "Text");
    return 1;
}

extern "C" int bbgpu_text_input_poll(char* out, uint64_t size) {
    if (!g_window) return 2;
    std::string text;
    const int state = g_window->PollTextInput(text);
    if (size) {
        const size_t n = std::min<size_t>(text.size(), size - 1);
        std::memcpy(out, text.data(), n);
        out[n] = 0;
    }
    return state;
}

extern "C" void bbgpu_apply_ready_preset(void) {
    bb_env_apply_ready_preset();
}

extern "C" int bbgpu_env_var_kind(const char* name, size_t name_len) {
    if (!name) return BINE_ENV_VAR_UNKNOWN;
    static constexpr struct {
        const char* name;
        uint16_t len;
        int16_t kind;
    } kKnownVars[] = {
#define BB_ENV(n, kind, text) {#n, static_cast<uint16_t>(sizeof(#n) - 1u), static_cast<int16_t>(BINE_ENV_VAR_##kind)},
#include "shim/bb_env_vars.def"
#undef BB_ENV
    };
    for (const auto& entry : kKnownVars) {
        if (entry.len == name_len && std::memcmp(entry.name, name, name_len) == 0) {
            return entry.kind;
        }
    }
    return BINE_ENV_VAR_UNKNOWN;
}

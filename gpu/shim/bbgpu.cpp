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
#include "bbport_settings.h"
#include "game_profile.h"
#include "bbport_copy.h"
#include <sys/resource.h>
#include "bbport_free_check.h"
#include "bbport_toggles.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include "common/polyfill_thread.h"
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include <SDL3/SDL.h>
#include "../bbgpu.h"
#include "platform/kernel/event_queue.h"
#include "platform/videoout/videoout.h"
#include "common/elf_info.h"
#include "common/logging/log.h"
#include "common/rdtsc.h"
#include "platform/errors.h"
#include "platform/f16c_emulation.h"
#include "platform/sse4a_emulation.h"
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
// runtime_memory.c
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
int runtime_memory_write_backing(uintptr_t address, const void* data, uint64_t size);
void runtime_memory_read_backing(uintptr_t address, void* data, uint64_t size);
uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size);
int runtime_memory_region(uintptr_t address, uintptr_t* start, uintptr_t* end, int* mapped);
const uint64_t* runtime_memory_generation(void);
void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write);
typedef void (*RuntimeGpuRange)(uintptr_t address, uint64_t size);
// runtime_kernel.c: one clock for guest and GPU timestamps
uint64_t runtime_process_time_us(void);
uint64_t runtime_process_time_counter(void);
uint64_t runtime_tsc_frequency(void);
int32_t* runtime_errno(void);
void runtime_memory_set_gpu_hooks(RuntimeGpuRange map, RuntimeGpuRange unmap, RuntimeGpuRange invalidate);
void runtime_memory_set_note_write_hook(RuntimeGpuRange note);
void runtime_memory_set_cpu_write_hook(RuntimeGpuRange hook);
void runtime_memory_set_host_only_allocations(uint64_t mask);
#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak)) int runtime_mods_count(void);
__attribute__((weak)) const char* runtime_mods_root(void);
__attribute__((weak)) int runtime_mods_enabled(int index);
__attribute__((weak)) int runtime_mods_usable(int index);
__attribute__((weak)) int runtime_mods_locked(int index);
__attribute__((weak)) const char* runtime_mods_folder(int index);
#else
int runtime_mods_count(void);
const char* runtime_mods_root(void);
int runtime_mods_enabled(int index);
int runtime_mods_usable(int index);
int runtime_mods_locked(int index);
const char* runtime_mods_folder(int index);
#endif
}

Frontend::WindowSDL* g_window = nullptr;

namespace BbGnm { void RegisterLib(Core::Loader::SymbolsResolver* sym); }
namespace BbAvPlayer { void RegisterLib(Core::Loader::SymbolsResolver* sym); }

namespace {
struct Symbol {
    std::string nid, library, module;
    u64 address;
};
std::vector<Symbol> g_symbols;
u32 g_sdk_version;
} // namespace

namespace Core::Loader {
void SymbolsResolver::AddSymbol(const char* nid, const char* library, const char* module, SymbolType,
                                u64 address) {
    g_symbols.push_back({nid, library, module, address});
}
} // namespace Core::Loader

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
extern "C" void __gcov_reset(void);
// Instrumented build (BB_PGO=generate): the game often ends through _exit (watchdog, guest
// exit), which skips the profile write at exit. Write every 30 s and reset: the files sum the
// intervals.
static void StartProfileWriter() {
    std::thread([] {
        Common::SetCurrentThreadName("bb:pgo");
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            __gcov_dump();
            __gcov_reset();
            std::printf("PGO: profile written\n");
        }
    }).detach();
}
#endif

static void RegisterShaderHostCallbacks() {
    GcnV2::ShaderHostCallbacks callbacks{};
    callbacks.defer_lane_select = []() -> bool { return Game::V2DeferLaneSelect(); };
    callbacks.lane_regions = []() -> bool { return Game::V2LaneRegions(); };
    callbacks.access_words = []() -> bool { return Game::V2AccessWords(); };
    callbacks.export_f16_direct = []() -> bool { return Game::V2ExportF16Direct(); };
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
        return Game::ResolveShaderAlias(alias, stage, hash);
    };
    GcnV2::SetShaderHostCallbacks(callbacks);
}

static const bool g_shader_host_callbacks_registered = [] {
    RegisterShaderHostCallbacks();
    return true;
}();

extern "C" int bbgpu_init(const BbGpuConfig* config) {
    RegisterShaderHostCallbacks();
    BbSettings::Load();
    BbAffinity::Start();
    // The user folder is part of the game profile search (profiles/<game>.toml): set it before
    // Select reads the profile.
    if (config->user_dir) setenv("BB_GPU_USER_DIR", config->user_dir, 0);
    // What the translator knows about this game (games/), before anything asks for it.
    Game::Select(config->serial);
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
    g_window_thread = std::thread([title, width, height] {
        Common::SetCurrentThreadName("bb:window");
        auto* window = new Frontend::WindowSDL(width, height, title.c_str());
        {
            std::scoped_lock lock{g_window_mutex};
            g_window = window;
            g_window_ready = true;
        }
        g_window_cv.notify_all();
        while (window->PollEvents()) {
            SDL_Delay(2);
        }
        LOG_INFO(Frontend, "Window closed by user");
        // _Exit runs no destructors: the driver's pipeline cache is saved here.
        Vulkan::DriverPcache::SaveOnExit();
        Vulkan::VsharpInPlace::Report(true);
        std::fflush(stdout);
        std::_Exit(0);
    });
    g_window_thread.detach();
    {
        std::unique_lock lock{g_window_mutex};
        g_window_cv.wait(lock, [] { return g_window_ready; });
    }
    Core::Loader::SymbolsResolver resolver;
    // GnmDriver creates the presenter that the VideoOut present thread uses.
    BbGnm::RegisterLib(&resolver);
    BbVideoOut::RegisterLib(&resolver);
    return 0;
}

extern "C" void bbgpu_register_kernel(void) {
    Core::Loader::SymbolsResolver resolver;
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

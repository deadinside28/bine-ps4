// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BineFrontendModule entry point for the PS4 frontend (`BineFrontendGetModule`).
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"

#ifdef BINE_STANDALONE_PS4
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "platform/errors.h"
#include "platform/kernel.h"
#include "platform/ps4_common.h"
#endif

#ifdef BINE_PS4_HAS_RUNTIME
#include "games/game_profile.h"
extern "C" {
#include "runtime.h"
#include "runtime_gpu_host.h"
#include "runtime_mods.h"

int bb_probe_main(int argc, char** argv);
int runtime_memory_vma_info(uintptr_t address, int* prot, int* type, uintptr_t* end);
int runtime_memory_region(uintptr_t address, uintptr_t* start, uintptr_t* end, int* mapped);
int runtime_memory_direct_phys(uintptr_t address, uint64_t* phys, uintptr_t* end);
const uint64_t* runtime_memory_generation(void);
int runtime_memory_pool_fd(void);
void runtime_memory_trap(uintptr_t address, uint64_t size, unsigned reason, int on);
unsigned runtime_memory_trap_reasons(uintptr_t address);
uint64_t runtime_tsc_frequency(void);
uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size);
void runtime_memory_read_backing(uintptr_t address, void* data, uint64_t size);
int runtime_memory_write_backing(uintptr_t address, const void* data, uint64_t size);
void* runtime_memory_backing_pointer(uint64_t phys);
void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write);
void runtime_memory_set_write_watch(uintptr_t address, uint64_t size, int watch);
typedef void (*Ps4GpuRange)(uintptr_t address, uint64_t size);
void runtime_memory_set_gpu_hooks(Ps4GpuRange map, Ps4GpuRange unmap, Ps4GpuRange invalidate);
void runtime_memory_set_note_write_hook(Ps4GpuRange note);
void runtime_memory_set_guest_chunk_allocator(int (*alloc)(uint64_t phys, uint64_t size));
void runtime_memory_set_guest_chunk_whole(int whole);
void runtime_memory_set_guest_chunk_private(int (*import_fn)(uint64_t phys, uint64_t size,
                                                             void* pointer));
void runtime_memory_set_guest_chunk_free(void (*free_chunk)(uint64_t phys, uint64_t size));
void runtime_memory_set_guest_lazy(int lazy);
void runtime_memory_note_pinned(uint64_t phys, uint64_t size);
void runtime_memory_discard_direct(uint64_t phys, uint64_t size);
void runtime_memory_set_host_only_allocations(uint64_t mask);

uint64_t runtime_process_time_us(void);
uint64_t runtime_process_time_counter(void);
extern volatile int runtime_restarting;
void bb_fault_wait(const char* what);
void runtime_re_watch_write_now(uint64_t address);
void runtime_re_watch_report(void);
int runtime_pad_prompt(const char* name, int prefer_mouse, char* label, int size);
unsigned runtime_pad_prompt_generation(void);
int runtime_pad_prompt_device(void);
int runtime_pad_mouse_look(void);
int runtime_pad_steam_only(void);
void runtime_sleep_stats(uint64_t* calls, uint64_t* ns);
void runtime_memory_trap_stats(uint64_t* wait_ns, uint64_t* apply_ns, uint64_t* calls,
                               uint64_t* bytes);
extern uint64_t runtime_disabled_optimizations;
extern uint64_t runtime_experiment_bits;
}
#endif

#include "bine/base.h"
#include "bine/frontend.h"

namespace {

#ifdef BINE_STANDALONE_PS4
std::atomic<uint32_t> g_standalone_sdk_version{0};
std::mutex g_image_mutex;
std::string g_loaded_image_path;
std::string g_loaded_title_id;
std::string g_loaded_user_dir;
std::string g_loaded_game_dir;
#endif

const BineGuestMemoryOps* StandaloneGuestMemory() {
    static const BineGuestMemoryOps ops = [] {
        BineGuestMemoryOps m{};
        bine_guest_memory_ops_init(&m);
#ifdef BINE_PS4_HAS_RUNTIME
        m.is_mapped = +[](uint64_t addr, uint64_t size) -> int {
            return runtime_memory_is_mapped(static_cast<uintptr_t>(addr), size);
        };
        m.vma_info = +[](uint64_t addr, int32_t* out_prot, int32_t* out_type,
                         uint64_t* out_end) -> int {
            int prot = 0, type = 0;
            uintptr_t end = 0;
            const int rc = runtime_memory_vma_info(static_cast<uintptr_t>(addr), &prot, &type, &end);
            if (out_prot) *out_prot = static_cast<int32_t>(prot);
            if (out_type) *out_type = static_cast<int32_t>(type);
            if (out_end) *out_end = static_cast<uint64_t>(end);
            return rc;
        };
        m.region_info = +[](uint64_t addr, uint64_t* out_start, uint64_t* out_end,
                            int32_t* out_mapped) -> int {
            uintptr_t start = 0, end = 0;
            int mapped = 0;
            const int rc =
                runtime_memory_region(static_cast<uintptr_t>(addr), &start, &end, &mapped);
            if (out_start) *out_start = static_cast<uint64_t>(start);
            if (out_end) *out_end = static_cast<uint64_t>(end);
            if (out_mapped) *out_mapped = static_cast<int32_t>(mapped);
            return rc;
        };
        m.direct_phys = +[](uint64_t addr, uint64_t* out_phys, uint64_t* out_end) -> int {
            uint64_t phys = 0;
            uintptr_t end = 0;
            const int rc = runtime_memory_direct_phys(static_cast<uintptr_t>(addr), &phys, &end);
            if (out_phys) *out_phys = phys;
            if (out_end) *out_end = static_cast<uint64_t>(end);
            return rc;
        };
        m.memory_generation = runtime_memory_generation;
        m.pool_fd = runtime_memory_pool_fd;
        m.set_trap = +[](uint64_t addr, uint64_t size, uint32_t reason, int32_t enable) {
            runtime_memory_trap(static_cast<uintptr_t>(addr), size, static_cast<unsigned>(reason),
                                static_cast<int>(enable));
        };
        m.trap_reasons = +[](uint64_t addr) -> uint32_t {
            return static_cast<uint32_t>(runtime_memory_trap_reasons(static_cast<uintptr_t>(addr)));
        };
        m.trap_covered = +[](uint64_t addr, uint64_t size) -> int {
            return runtime_memory_trap_covered(static_cast<uintptr_t>(addr), size);
        };
        m.fault_recover_slot = +[]() -> void** {
            return reinterpret_cast<void**>(&runtime_fault_recover);
        };
        m.tsc_frequency = runtime_tsc_frequency;
        m.read_guest = +[](uint64_t addr, void* out_data, uint64_t size) -> int {
            if (!runtime_memory_is_mapped(static_cast<uintptr_t>(addr), size)) return 0;
            std::memcpy(out_data, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)),
                        static_cast<size_t>(size));
            return 1;
        };
        m.write_guest = +[](uint64_t addr, const void* data, uint64_t size) -> int {
            if (!runtime_memory_is_mapped(static_cast<uintptr_t>(addr), size)) return 0;
            std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), data,
                        static_cast<size_t>(size));
            return 1;
        };
        m.clamp_range = +[](uint64_t addr, uint64_t size) -> uint64_t {
            return runtime_memory_clamp(static_cast<uintptr_t>(addr), size);
        };
        m.read_backing = +[](uint64_t addr, void* out_data, uint64_t size) {
            runtime_memory_read_backing(static_cast<uintptr_t>(addr), out_data, size);
        };
        m.write_backing = +[](uint64_t addr, const void* data, uint64_t size) -> int {
            return runtime_memory_write_backing(static_cast<uintptr_t>(addr), data, size);
        };
        m.backing_pointer = runtime_memory_backing_pointer;
        m.gpu_protect = +[](uint64_t addr, uint64_t size, int32_t read, int32_t write) {
            runtime_memory_gpu_protect(static_cast<uintptr_t>(addr), size, static_cast<int>(read),
                                       static_cast<int>(write));
        };
        m.set_write_watch = +[](uint64_t addr, uint64_t size, int32_t watch) {
            runtime_memory_set_write_watch(static_cast<uintptr_t>(addr), size,
                                           static_cast<int>(watch));
        };
        m.set_gpu_hooks = +[](BineGuestRangeCallback map, BineGuestRangeCallback unmap,
                                BineGuestRangeCallback invalidate) {
            runtime_memory_set_gpu_hooks(reinterpret_cast<Ps4GpuRange>(map),
                                         reinterpret_cast<Ps4GpuRange>(unmap),
                                         reinterpret_cast<Ps4GpuRange>(invalidate));
        };
        m.set_note_write_hook = +[](BineGuestRangeCallback note) {
            runtime_memory_set_note_write_hook(reinterpret_cast<Ps4GpuRange>(note));
        };
        m.set_cpu_write_hook = +[](BineGuestRangeCallback hook) {
            runtime_memory_set_cpu_write_hook(reinterpret_cast<Ps4GpuRange>(hook));
        };
        m.set_chunk_bump_hook = +[](BineGuestRangeCallback hook) {
            runtime_memory_set_chunk_bump_hook(reinterpret_cast<Ps4GpuRange>(hook));
        };
        m.set_guest_chunk_allocator = runtime_memory_set_guest_chunk_allocator;
        m.set_guest_chunk_whole = +[](int32_t whole) {
            runtime_memory_set_guest_chunk_whole(static_cast<int>(whole));
        };
        m.set_guest_chunk_private = runtime_memory_set_guest_chunk_private;
        m.set_guest_chunk_free = runtime_memory_set_guest_chunk_free;
        m.set_guest_lazy = +[](int32_t lazy) {
            runtime_memory_set_guest_lazy(static_cast<int>(lazy));
        };
        m.note_pinned = runtime_memory_note_pinned;
        m.discard_direct = runtime_memory_discard_direct;
        m.set_host_only_allocations = runtime_memory_set_host_only_allocations;
#endif
        return m;
    }();
    return &ops;
}

BineGameHints* StandaloneGameHintsStorage() {
    static BineGameHints hints = [] {
        BineGameHints h{};
        bine_game_hints_init(&h);
#ifdef BINE_PS4_HAS_RUNTIME
        Game::FillGameHints(h, nullptr);
#else
        h.flags = BINE_HINT_SHADER_V2_COMPUTE | BINE_HINT_INDIRECT_DRAW_GUARD;
#endif
        return h;
    }();
    return &hints;
}

const BineModHostOps* StandaloneModHost() {
    static const BineModHostOps ops = [] {
        BineModHostOps mods{};
        bine_mod_host_ops_init(&mods);
#ifdef BINE_PS4_HAS_RUNTIME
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
#endif
        return mods;
    }();
    return &ops;
}

const BineRuntimeServices* StandaloneRuntimeServices() {
    static const BineRuntimeServices svc = [] {
        BineRuntimeServices s{};
        bine_runtime_services_init(&s);
#ifdef BINE_PS4_HAS_RUNTIME
        s.process_time_us = runtime_process_time_us;
        s.process_time_counter = runtime_process_time_counter;
        s.guest_errno_ptr = runtime_errno;
        s.thread_attach_host = runtime_thread_attach_host;
        s.restarting_ptr = +[]() -> const volatile int32_t* {
            static_assert(sizeof(runtime_restarting) == sizeof(int32_t));
            return reinterpret_cast<const volatile int32_t*>(&runtime_restarting);
        };
        s.fault_wait = bb_fault_wait;
        s.rewatch_write_now = runtime_re_watch_write_now;
        s.rewatch_report = runtime_re_watch_report;
        s.file_host_path = runtime_file_host_path;
        s.pad_prompt = runtime_pad_prompt;
        s.pad_prompt_generation = +[]() -> uint32_t {
            return static_cast<uint32_t>(runtime_pad_prompt_generation());
        };
        s.pad_prompt_device = runtime_pad_prompt_device;
        s.pad_mouse_look = runtime_pad_mouse_look;
        s.pad_steam_only = runtime_pad_steam_only;
        s.heap_growths = runtime_heap_growths;
        s.sleep_stats = runtime_sleep_stats;
        s.trap_stats = runtime_memory_trap_stats;
        s.wait_report = runtime_wait_report;
        s.disabled_optimizations_ptr = +[]() -> const uint64_t* {
            return &runtime_disabled_optimizations;
        };
        s.experiment_bits_ptr = +[]() -> const uint64_t* {
            return &runtime_experiment_bits;
        };
        s.low_map = runtime_low_map;
        s.restart = runtime_restart;
#endif
        return s;
    }();
    return &svc;
}

int Ps4FrontendInit(const BineCoreApi* core_api) {
    if (!core_api || core_api->abi_version != BINE_FRONTEND_ABI_VERSION ||
        core_api->struct_size < sizeof(BineCoreApi)) {
        return -1;
    }
    BinePs4::SetCoreApi(core_api);
#ifdef BINE_PS4_HAS_RUNTIME
    if (core_api->gpu_host) {
        runtime_set_gpu_host_api(core_api->gpu_host);
    }
#endif
    const BineGuestMemoryOps* mem = BinePs4::g_guest_memory.load(std::memory_order_acquire);
    const BineGameHints* hints = BinePs4::g_game_hints.load(std::memory_order_acquire);
    const BineModHostOps* mods = BinePs4::g_mod_host.load(std::memory_order_acquire);
    const BineRuntimeServices* svc = BinePs4::g_runtime_services.load(std::memory_order_acquire);

    if (!mem) mem = StandaloneGuestMemory();
    if (!hints) hints = StandaloneGameHintsStorage();
    if (!mods) mods = StandaloneModHost();
    if (!svc) svc = StandaloneRuntimeServices();
    BinePs4::RegisterFrontendTables(mem, hints, mods, svc);

    if (core_api->register_guest_memory) {
        core_api->register_guest_memory(mem);
    }
    if (core_api->set_game_hints) {
        core_api->set_game_hints(hints);
    }
    if (core_api->register_mod_host) {
        core_api->register_mod_host(mods);
    }
    if (core_api->register_frontend_hooks) {
        if (const BineFrontendUiHooks* ui_hooks =
                BinePs4::g_frontend_ui_hooks.load(std::memory_order_acquire)) {
            core_api->register_frontend_hooks(ui_hooks);
        }
    }
    return 0;
}

void Ps4FrontendShutdown(void) {
#ifdef BINE_STANDALONE_PS4
    g_standalone_sdk_version.store(0u, std::memory_order_release);
    {
        std::lock_guard lock(g_image_mutex);
        g_loaded_image_path.clear();
        g_loaded_title_id.clear();
        g_loaded_user_dir.clear();
        g_loaded_game_dir.clear();
    }
#endif
#ifdef BINE_PS4_HAS_RUNTIME
    runtime_set_gpu_host_api(nullptr);
#endif
    BinePs4::SetCoreApi(nullptr);
}

int Ps4FrontendLoadImage(const BineFrontendImageDesc* desc) {
    if (!desc || desc->abi_version != BINE_FRONTEND_ABI_VERSION ||
        desc->struct_size < sizeof(BineFrontendImageDesc)) {
        return -1;
    }
#ifdef BINE_STANDALONE_PS4
    g_standalone_sdk_version.store(desc->sdk_version, std::memory_order_release);
    {
        std::lock_guard lock(g_image_mutex);
        g_loaded_image_path = desc->image_path ? desc->image_path : "";
        g_loaded_title_id = desc->title_id ? desc->title_id : "";
        g_loaded_user_dir = desc->user_dir ? desc->user_dir : "";
        g_loaded_game_dir = desc->game_dir ? desc->game_dir : "";
    }
#ifdef BINE_PS4_HAS_RUNTIME
    if (desc->title_id && desc->title_id[0]) {
        Game::Select(desc->title_id);
        Game::FillGameHints(*StandaloneGameHintsStorage(), desc->title_id);
        if (const BineCoreApi* api = BinePs4::CoreApi(); api && api->set_game_hints) {
            api->set_game_hints(StandaloneGameHintsStorage());
        }
    }
#endif
#endif
    return 0;
}

int Ps4FrontendRun(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] && std::strcmp(argv[i], "--self-test") == 0) {
            return 0;
        }
    }
#ifdef BINE_PS4_HAS_RUNTIME
    if (!BinePs4::GpuHost()) {
        std::fprintf(
            stderr,
            "bine-ps4: no GPU host backend attached; run via bb-probe or attach BineGpuHostApi\n");
        return 1;
    }
    if (argc > 1) {
        return bb_probe_main(argc, argv);
    }
    std::string image_path;
    std::string user_dir;
    std::string game_dir;
    {
        std::lock_guard lock(g_image_mutex);
        image_path = g_loaded_image_path;
        user_dir = g_loaded_user_dir;
        game_dir = g_loaded_game_dir;
    }
    if (image_path.empty()) {
        return 0;
    }
    std::vector<std::string> storage;
    storage.emplace_back("bine-ps4");
    storage.push_back(std::move(image_path));
    if (!game_dir.empty()) {
        storage.emplace_back("--app0");
        storage.push_back(std::move(game_dir));
    }
    if (!user_dir.empty()) {
        storage.emplace_back("--user");
        storage.push_back(std::move(user_dir));
    }
    std::vector<char*> args;
    args.reserve(storage.size() + 1);
    for (std::string& s : storage) {
        args.push_back(s.data());
    }
    args.push_back(nullptr);
    return bb_probe_main(static_cast<int>(storage.size()), args.data());
#else
    return 0;
#endif
}

int Ps4FrontendHandleFault(void* ucontext, void* fault_address) {
    const BineGpuHostApi* gpu = BinePs4::GpuHost();
    if (gpu && gpu->handle_fault) {
        return gpu->handle_fault(ucontext, fault_address);
    }
    return 0;
}

int Ps4FrontendPollInput(void) {
    return 0;
}

const BineGuestMemoryOps* Ps4GetMemoryOps(void) {
    const BineGuestMemoryOps* mem = BinePs4::g_guest_memory.load(std::memory_order_acquire);
    return mem ? mem : StandaloneGuestMemory();
}

const BineGameHints* Ps4GetGameHints(void) {
    const BineGameHints* hints = BinePs4::g_game_hints.load(std::memory_order_acquire);
    return hints ? hints : StandaloneGameHintsStorage();
}

const BineModHostOps* Ps4GetModHostOps(void) {
    const BineModHostOps* mods = BinePs4::g_mod_host.load(std::memory_order_acquire);
    return mods ? mods : StandaloneModHost();
}

const BineRuntimeServices* Ps4GetRuntimeServices(void) {
    const BineRuntimeServices* svc = BinePs4::g_runtime_services.load(std::memory_order_acquire);
    return svc ? svc : StandaloneRuntimeServices();
}

const BineFrontendModule g_ps4_frontend_module = [] {
    BineFrontendModule mod{};
    bine_frontend_module_init(&mod);
    mod.frontend_id = "bine.ps4";
    mod.frontend_name = "bine PS4 Native Frontend";
    mod.frontend_version = 1u;
    mod.flags = 0u;
    mod.init = Ps4FrontendInit;
    mod.shutdown = Ps4FrontendShutdown;
    mod.load_image = Ps4FrontendLoadImage;
    mod.run = Ps4FrontendRun;
    mod.handle_fault = Ps4FrontendHandleFault;
    mod.poll_input = Ps4FrontendPollInput;
    mod.get_memory_ops = Ps4GetMemoryOps;
    mod.get_game_hints = Ps4GetGameHints;
    mod.get_mod_host_ops = Ps4GetModHostOps;
    mod.get_runtime_services = Ps4GetRuntimeServices;
    return mod;
}();

} // namespace

#ifdef BINE_STANDALONE_PS4
namespace Libraries::Kernel {

u64 PS4_SYSV_ABI sceKernelGetTscFrequency() {
    return BinePs4::Host::TscFrequency();
}

u64 PS4_SYSV_ABI sceKernelReadTsc() {
    return BinePs4::FencedRDTSC();
}

u64 PS4_SYSV_ABI sceKernelGetProcessTime() {
    const BineRuntimeServices* s = BinePs4::HostRuntimeServices();
    return (s && s->process_time_us) ? s->process_time_us() : 0ull;
}

u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounter() {
    const BineRuntimeServices* s = BinePs4::HostRuntimeServices();
    return (s && s->process_time_counter) ? s->process_time_counter() : 0ull;
}

u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounterFrequency() {
    return 1'000'000'000ull;
}

s32 PS4_SYSV_ABI sceKernelIsNeoMode() {
    return 0;
}

s32 PS4_SYSV_ABI sceKernelGetCompiledSdkVersion(s32* ver) {
    if (!ver) {
        return BbErr::KernelInvalid;
    }
    *ver = static_cast<s32>(g_standalone_sdk_version.load(std::memory_order_acquire));
    return BbErr::Ok;
}

s32 PS4_SYSV_ABI sceKernelUsleep(u32 microseconds) {
    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
    return BbErr::Ok;
}

int* PS4_SYSV_ABI __Error() {
    const BineRuntimeServices* s = BinePs4::HostRuntimeServices();
    if (s && s->guest_errno_ptr) {
        if (int* p = s->guest_errno_ptr()) {
            return p;
        }
    }
    static int fallback_errno = 0;
    return &fallback_errno;
}

} // namespace Libraries::Kernel
#endif

BINE_API_EXPORT const BineFrontendModule* BineFrontendGetModule(uint32_t sdk_abi_version) {
    if (sdk_abi_version == 0u || sdk_abi_version > BINE_FRONTEND_ABI_VERSION) {
        return nullptr;
    }
    return &g_ps4_frontend_module;
}

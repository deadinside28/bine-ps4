// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Initial BineFrontendModule entry point for the PS4 frontend (`BineFrontendGetModule`).
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"

#ifdef BINE_STANDALONE_PS4
#include <atomic>
#include <chrono>
#include <thread>
#include "platform/errors.h"
#include "platform/kernel.h"
#include "platform/ps4_common.h"
#endif

#include "bine/base.h"
#include "bine/frontend.h"

namespace {

#ifdef BINE_STANDALONE_PS4
std::atomic<uint32_t> g_standalone_sdk_version{0};
#endif

int Ps4FrontendInit(const BineCoreApi* core_api) {
    if (!core_api || core_api->abi_version != BINE_FRONTEND_ABI_VERSION ||
        core_api->struct_size < sizeof(BineCoreApi)) {
        return -1;
    }
    BinePs4::SetCoreApi(core_api);
    if (core_api->register_guest_memory) {
        if (const BineGuestMemoryOps* mem =
                BinePs4::g_guest_memory.load(std::memory_order_acquire)) {
            core_api->register_guest_memory(mem);
        }
    }
    if (core_api->set_game_hints) {
        if (const BineGameHints* hints = BinePs4::g_game_hints.load(std::memory_order_acquire)) {
            core_api->set_game_hints(hints);
        }
    }
    if (core_api->register_mod_host) {
        if (const BineModHostOps* mods = BinePs4::g_mod_host.load(std::memory_order_acquire)) {
            core_api->register_mod_host(mods);
        }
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
#endif
    return 0;
}

const BineGuestMemoryOps* Ps4GetMemoryOps(void) {
    return BinePs4::g_guest_memory.load(std::memory_order_acquire);
}

const BineGameHints* Ps4GetGameHints(void) {
    return BinePs4::g_game_hints.load(std::memory_order_acquire);
}

const BineModHostOps* Ps4GetModHostOps(void) {
    return BinePs4::g_mod_host.load(std::memory_order_acquire);
}

const BineRuntimeServices* Ps4GetRuntimeServices(void) {
    return BinePs4::g_runtime_services.load(std::memory_order_acquire);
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

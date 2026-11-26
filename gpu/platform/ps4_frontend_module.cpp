// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Initial BineFrontendModule entry point for the PS4 frontend (`BineFrontendGetModule`).
#include "platform/ps4_core_api.h"

#include "bine/base.h"
#include "bine/frontend.h"

namespace {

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
    BinePs4::SetCoreApi(nullptr);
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
    mod.get_memory_ops = Ps4GetMemoryOps;
    mod.get_game_hints = Ps4GetGameHints;
    mod.get_mod_host_ops = Ps4GetModHostOps;
    mod.get_runtime_services = Ps4GetRuntimeServices;
    return mod;
}();

} // namespace

BINE_API_EXPORT const BineFrontendModule* BineFrontendGetModule(uint32_t sdk_abi_version) {
    if (sdk_abi_version == 0u || sdk_abi_version > BINE_FRONTEND_ABI_VERSION) {
        return nullptr;
    }
    return &g_ps4_frontend_module;
}

// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/bine_host_bridge.h"

namespace BineHost {
namespace detail {

namespace {
constexpr uint64_t g_default_zero_generation = 0;
const uint64_t* DefaultMemoryGenerationPtr() {
    return &g_default_zero_generation;
}
uint64_t DefaultTscFrequency() {
    return 1000000000ull;
}
constexpr BineGuestMemoryOps MakeDefaultGuestMemory() {
    BineGuestMemoryOps ops{};
    ops.struct_size = static_cast<uint32_t>(sizeof(ops));
    ops.abi_version = BINE_FRONTEND_ABI_VERSION;
    ops.memory_generation = DefaultMemoryGenerationPtr;
    ops.tsc_frequency = DefaultTscFrequency;
    return ops;
}
constexpr BineModHostOps MakeDefaultModHost() {
    BineModHostOps ops{};
    ops.struct_size = static_cast<uint32_t>(sizeof(ops));
    ops.abi_version = BINE_FRONTEND_ABI_VERSION;
    return ops;
}
constexpr BineGameHints MakeDefaultGameHints() {
    BineGameHints hints{};
    hints.struct_size = static_cast<uint32_t>(sizeof(hints));
    hints.abi_version = BINE_FRONTEND_ABI_VERSION;
    hints.flags = BINE_HINT_SHADER_V2_COMPUTE | BINE_HINT_INDIRECT_DRAW_GUARD;
    return hints;
}
constexpr BineRuntimeServices MakeDefaultRuntimeServices() {
    BineRuntimeServices svc{};
    svc.struct_size = static_cast<uint32_t>(sizeof(svc));
    svc.abi_version = BINE_FRONTEND_ABI_VERSION;
    return svc;
}
constexpr BineFrontendUiHooks MakeDefaultFrontendUiHooks() {
    BineFrontendUiHooks hooks{};
    hooks.struct_size = static_cast<uint32_t>(sizeof(hooks));
    hooks.abi_version = BINE_FRONTEND_ABI_VERSION;
    return hooks;
}
} // namespace

// Constant-initialized so pre-main Register* calls from bbgpu.cpp are never clobbered by TU init order.
constinit BineGuestMemoryOps g_default_guest_memory = MakeDefaultGuestMemory();
constinit BineModHostOps g_default_mod_host = MakeDefaultModHost();
constinit BineGameHints g_default_game_hints = MakeDefaultGameHints();
constinit BineRuntimeServices g_default_runtime_services = MakeDefaultRuntimeServices();
constinit BineFrontendUiHooks g_default_frontend_hooks = MakeDefaultFrontendUiHooks();

constinit std::atomic<const BineGuestMemoryOps*> g_guest_memory{&g_default_guest_memory};
constinit std::atomic<const BineModHostOps*> g_mod_host{&g_default_mod_host};
constinit std::atomic<const BineGameHints*> g_game_hints{&g_default_game_hints};
constinit std::atomic<const BineRuntimeServices*> g_runtime_services{&g_default_runtime_services};
constinit std::atomic<const BineCoreApi*> g_core_api{nullptr};
constinit std::atomic<GameProfileSelectFn> g_profile_select{nullptr};
constinit std::atomic<const BineFrontendUiHooks*> g_frontend_hooks{&g_default_frontend_hooks};

constinit thread_local sigjmp_buf* g_fallback_fault_recover = nullptr;

} // namespace detail

void RegisterGuestMemory(const BineGuestMemoryOps* ops) noexcept {
    if (ops && ops->struct_size >= sizeof(BineGuestMemoryOps)) {
        detail::g_default_guest_memory = *ops;
        detail::g_guest_memory.store(&detail::g_default_guest_memory, std::memory_order_release);
    } else if (ops) {
        BineGuestMemoryOps copy = detail::g_default_guest_memory;
        const size_t n = ops->struct_size < sizeof(copy) ? ops->struct_size : sizeof(copy);
        std::memcpy(&copy, ops, n);
        copy.struct_size = static_cast<uint32_t>(sizeof(copy));
        detail::g_default_guest_memory = copy;
        detail::g_guest_memory.store(&detail::g_default_guest_memory, std::memory_order_release);
    }
}

void RegisterModHost(const BineModHostOps* ops) noexcept {
    if (ops && ops->struct_size >= sizeof(BineModHostOps)) {
        detail::g_default_mod_host = *ops;
        detail::g_mod_host.store(&detail::g_default_mod_host, std::memory_order_release);
    } else if (ops) {
        BineModHostOps copy = detail::g_default_mod_host;
        const size_t n = ops->struct_size < sizeof(copy) ? ops->struct_size : sizeof(copy);
        std::memcpy(&copy, ops, n);
        copy.struct_size = static_cast<uint32_t>(sizeof(copy));
        detail::g_default_mod_host = copy;
        detail::g_mod_host.store(&detail::g_default_mod_host, std::memory_order_release);
    }
}

void RegisterGameHints(const BineGameHints* hints) noexcept {
    if (hints && hints->struct_size >= sizeof(BineGameHints)) {
        detail::g_default_game_hints = *hints;
        detail::g_game_hints.store(&detail::g_default_game_hints, std::memory_order_release);
    } else if (hints) {
        BineGameHints copy = detail::g_default_game_hints;
        const size_t n = hints->struct_size < sizeof(copy) ? hints->struct_size : sizeof(copy);
        std::memcpy(&copy, hints, n);
        copy.struct_size = static_cast<uint32_t>(sizeof(copy));
        detail::g_default_game_hints = copy;
        detail::g_game_hints.store(&detail::g_default_game_hints, std::memory_order_release);
    }
}

void RegisterRuntimeServices(const BineRuntimeServices* svc) noexcept {
    if (svc && svc->struct_size >= sizeof(BineRuntimeServices)) {
        detail::g_default_runtime_services = *svc;
        detail::g_runtime_services.store(&detail::g_default_runtime_services,
                                         std::memory_order_release);
    } else if (svc) {
        BineRuntimeServices copy = detail::g_default_runtime_services;
        const size_t n = svc->struct_size < sizeof(copy) ? svc->struct_size : sizeof(copy);
        std::memcpy(&copy, svc, n);
        copy.struct_size = static_cast<uint32_t>(sizeof(copy));
        detail::g_default_runtime_services = copy;
        detail::g_runtime_services.store(&detail::g_default_runtime_services,
                                         std::memory_order_release);
    }
}

void RegisterCoreApi(const BineCoreApi* api) noexcept {
    detail::g_core_api.store(api, std::memory_order_release);
}

void RegisterGameProfileSelector(GameProfileSelectFn fn) noexcept {
    detail::g_profile_select.store(fn, std::memory_order_release);
}

int RegisterFrontendUiHooks(const BineFrontendUiHooks* hooks) noexcept {
    if (!hooks) return -1;
    if (hooks->struct_size >= sizeof(BineFrontendUiHooks)) {
        detail::g_default_frontend_hooks = *hooks;
    } else {
        BineFrontendUiHooks copy = detail::g_default_frontend_hooks;
        const size_t n = hooks->struct_size < sizeof(copy) ? hooks->struct_size : sizeof(copy);
        std::memcpy(&copy, hooks, n);
        copy.struct_size = static_cast<uint32_t>(sizeof(copy));
        detail::g_default_frontend_hooks = copy;
    }
    detail::g_frontend_hooks.store(&detail::g_default_frontend_hooks, std::memory_order_release);
    return 0;
}

} // namespace BineHost

// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/bine_host_bridge.h"

namespace BineHost {
namespace detail {

namespace {
const uint64_t* DefaultMemoryGenerationPtr() {
    static const uint64_t zero = 0;
    return &zero;
}
uint64_t DefaultTscFrequency() {
    return 1000000000ull;
}
BineGuestMemoryOps MakeDefaultGuestMemory() {
    BineGuestMemoryOps ops{};
    bine_guest_memory_ops_init(&ops);
    ops.memory_generation = DefaultMemoryGenerationPtr;
    ops.tsc_frequency = DefaultTscFrequency;
    return ops;
}
BineModHostOps MakeDefaultModHost() {
    BineModHostOps ops{};
    bine_mod_host_ops_init(&ops);
    return ops;
}
BineGameHints MakeDefaultGameHints() {
    BineGameHints hints{};
    bine_game_hints_init(&hints);
    hints.flags = BINE_HINT_SHADER_V2_COMPUTE | BINE_HINT_INDIRECT_DRAW_GUARD;
    return hints;
}
BineRuntimeServices MakeDefaultRuntimeServices() {
    BineRuntimeServices svc{};
    bine_runtime_services_init(&svc);
    return svc;
}
} // namespace

BineGuestMemoryOps g_default_guest_memory = MakeDefaultGuestMemory();
BineModHostOps g_default_mod_host = MakeDefaultModHost();
BineGameHints g_default_game_hints = MakeDefaultGameHints();
BineRuntimeServices g_default_runtime_services = MakeDefaultRuntimeServices();

std::atomic<const BineGuestMemoryOps*> g_guest_memory{&g_default_guest_memory};
std::atomic<const BineModHostOps*> g_mod_host{&g_default_mod_host};
std::atomic<const BineGameHints*> g_game_hints{&g_default_game_hints};
std::atomic<const BineRuntimeServices*> g_runtime_services{&g_default_runtime_services};
std::atomic<const BineCoreApi*> g_core_api{nullptr};
std::atomic<GameProfileSelectFn> g_profile_select{nullptr};

thread_local sigjmp_buf* g_fallback_fault_recover = nullptr;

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

} // namespace BineHost

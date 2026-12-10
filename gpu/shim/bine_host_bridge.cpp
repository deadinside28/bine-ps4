// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/bine_host_bridge.h"

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
extern "C" {
__attribute__((weak)) void bine_core_host_register_guest_memory(const BineGuestMemoryOps* ops);
__attribute__((weak)) void bine_core_host_register_mod_host(const BineModHostOps* ops);
__attribute__((weak)) void bine_core_host_register_game_hints(const BineGameHints* hints);
__attribute__((weak)) void bine_core_host_register_runtime_services(const BineRuntimeServices* svc);
}
#endif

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
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    if (bine_core_host_register_guest_memory != nullptr) {
        bine_core_host_register_guest_memory(ops);
    }
#endif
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
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    if (bine_core_host_register_mod_host != nullptr) {
        bine_core_host_register_mod_host(ops);
    }
#endif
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
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    if (bine_core_host_register_game_hints != nullptr) {
        bine_core_host_register_game_hints(hints);
    }
#endif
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
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    if (bine_core_host_register_runtime_services != nullptr) {
        bine_core_host_register_runtime_services(svc);
    }
#endif
}

void RegisterCoreApi(const BineCoreApi* api) noexcept {
    detail::g_core_api.store(api, std::memory_order_release);
}

namespace {
int StandaloneShouldLog(void*, uint32_t) { return 0; }
void StandaloneLogWrite(void*, uint32_t, const char*, const char*, uint32_t, const char*) {}
void StandaloneLogMessage(uint32_t, const char*, const char*, uint32_t, const char*) {}
const char* StandaloneEnvStr(void*, const char*) { return ""; }
int StandaloneEnvBool(void*, const char*, int default_value) { return default_value; }
int64_t StandaloneEnvInt(void*, const char*, int64_t fallback) { return fallback; }
double StandaloneEnvFloat(void*, const char*, double fallback) { return fallback; }
int StandaloneEnvExpBit(void*, uint64_t) { return 0; }
int StandaloneEnvVarKind(void*, const char*) { return BINE_ENV_VAR_UNKNOWN; }
void StandaloneEnvApplyPresets(void*) {}
int StandaloneGetEnvBool(const char*, int default_value) { return default_value; }
int64_t StandaloneGetEnvInt(const char*, int64_t fallback) { return fallback; }
const char* StandaloneGetEnvStr(const char*) { return ""; }
int StandaloneExperimentBit(uint64_t) { return 0; }
int StandaloneSetGameHints(const BineGameHints* h) {
    RegisterGameHints(h);
    return 0;
}
int StandaloneRegisterGuestMemory(const BineGuestMemoryOps* m) {
    RegisterGuestMemory(m);
    return 0;
}
int StandaloneRegisterModHost(const BineModHostOps* m) {
    RegisterModHost(m);
    return 0;
}
int StandaloneNotifyTrophy(int32_t, const char*, const char*) { return 0; }
int StandaloneRegisterDevHost(const void*) { return 0; }

int StandaloneSinkSubmitGfx(void*, uint64_t, uint32_t, uint32_t) { return 0; }
int StandaloneSinkSubmitCompute(void*, uint32_t, uint64_t, uint32_t, uint32_t) { return 0; }
int StandaloneSinkPresent(void*, uint32_t, uint64_t, uint32_t) { return 0; }
void StandaloneSinkRange(void*, uint64_t, uint64_t) {}

const char* StandaloneSysUserCacheDir(void) { return "user/cache"; }
const char* StandaloneSysGameSerial(void) { return ""; }
uint32_t StandaloneSysZeroU32(void) { return 0u; }
uint32_t StandaloneSysVblankFreq(void) { return 60u; }
uint32_t StandaloneSysWidth(void) { return 1920u; }
uint32_t StandaloneSysHeight(void) { return 1080u; }
void StandaloneSysLoadKnowledge(const char*, const char*) {}
int StandaloneSysResolveAlias(const char*, const char*, uint64_t*) { return 0; }
void StandaloneSysRegisterAv(BineAccessViolationCallbackFn, uint32_t) {}
void StandaloneSysInvalidateMem(uint64_t, uint64_t) {}
int StandaloneSysWriteMem(uint64_t, const void*, uint64_t) { return 0; }
int StandaloneSysReadMem(uint64_t, void*, uint64_t) { return 0; }
const char* StandaloneSysPresentMode(void) { return "fifo"; }

const BineCoreApi* BuildStandaloneCoreApi(const BineShaderCoreApi* shader_core_api) {
    static const BineLogSink log_sink = [] {
        BineLogSink s{};
        bine_log_sink_init(&s);
        s.should_log = StandaloneShouldLog;
        s.write = StandaloneLogWrite;
        return s;
    }();
    static const BineEnvOps env_ops = [] {
        BineEnvOps e{};
        bine_env_ops_init(&e);
        e.get_str = StandaloneEnvStr;
        e.get_bool = StandaloneEnvBool;
        e.get_int = StandaloneEnvInt;
        e.get_float = StandaloneEnvFloat;
        e.experiment_bit = StandaloneEnvExpBit;
        e.env_var_kind = StandaloneEnvVarKind;
        e.apply_presets = StandaloneEnvApplyPresets;
        return e;
    }();
    static const BineCommandSink cmd_sink = [] {
        BineCommandSink c{};
        c.struct_size = static_cast<uint32_t>(sizeof(c));
        c.abi_version = BINE_FRONTEND_ABI_VERSION;
        c.submit_gfx = StandaloneSinkSubmitGfx;
        c.submit_compute = StandaloneSinkSubmitCompute;
        c.present = StandaloneSinkPresent;
        c.invalidate_memory = StandaloneSinkRange;
        c.note_asset_write = StandaloneSinkRange;
        c.on_cpu_write = StandaloneSinkRange;
        return c;
    }();
    static const BineHostSystemOps sys_ops = [] {
        BineHostSystemOps s{};
        bine_host_system_ops_init(&s);
        s.get_user_cache_dir = StandaloneSysUserCacheDir;
        s.get_game_serial = StandaloneSysGameSerial;
        s.get_psf_flags = StandaloneSysZeroU32;
        s.get_vblank_frequency = StandaloneSysVblankFreq;
        s.get_frame_limit = StandaloneSysZeroU32;
        s.get_internal_width = StandaloneSysWidth;
        s.get_internal_height = StandaloneSysHeight;
        s.get_emulator_flags = StandaloneSysZeroU32;
        s.load_knowledge = StandaloneSysLoadKnowledge;
        s.resolve_shader_alias = StandaloneSysResolveAlias;
        s.register_av_handler = StandaloneSysRegisterAv;
        s.invalidate_gpu_memory = StandaloneSysInvalidateMem;
        s.try_write_backing = StandaloneSysWriteMem;
        s.copy_sparse_memory = StandaloneSysReadMem;
        s.get_present_mode = StandaloneSysPresentMode;
        return s;
    }();
    static BineCoreApi api = [&] {
        BineCoreApi a{};
        a.struct_size = static_cast<uint32_t>(sizeof(a));
        a.abi_version = BINE_FRONTEND_ABI_VERSION;
        a.log_sink = &log_sink;
        a.env_ops = &env_ops;
        a.log_message = StandaloneLogMessage;
        a.get_env_bool = StandaloneGetEnvBool;
        a.get_env_int = StandaloneGetEnvInt;
        a.get_env_str = StandaloneGetEnvStr;
        a.experiment_bit = StandaloneExperimentBit;
        a.set_game_hints = StandaloneSetGameHints;
        a.register_guest_memory = StandaloneRegisterGuestMemory;
        a.register_mod_host = StandaloneRegisterModHost;
        a.notify_trophy = StandaloneNotifyTrophy;
        a.register_dev_host = StandaloneRegisterDevHost;
        a.command_sink = &cmd_sink;
        a.system_ops = &sys_ops;
        a.spirv_header_magic = 0x07230203u;
        a.pm4_type3_base = 0xC0000000u;
        a.register_frontend_hooks = RegisterFrontendUiHooks;
        return a;
    }();
    if (shader_core_api) {
        api.shader_core_api = shader_core_api;
    }
    return &api;
}
} // namespace

const BineCoreApi* EnsureStandaloneCoreApi(const BineShaderCoreApi* shader_core_api) noexcept {
    if (const BineCoreApi* existing = CoreApi()) {
        return existing;
    }
    const BineCoreApi* api = BuildStandaloneCoreApi(shader_core_api);
    RegisterCoreApi(api);
    return api;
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

// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// C++ boundary layer for the PS4 frontend (`gpu/games`, `gpu/platform`, `gpu/cp`, `gpu/gnm_lib`,
// `gpu/gcn`) built over pure C99 `include/bine/base.h` and `include/bine/frontend.h`.
// Replaces direct reverse includes of `common/types.h`, `shim/bb_env.h`, `common/assert.h`,
// `common/logging/log.h`, and `common/time_points.h`.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if __has_include(<fmt/format.h>)
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#elif defined(BINE_TASK1_STANDALONE_TEST)
namespace fmt {
template <typename... Args>
inline std::string format(const char* fmt_str, const Args&...) {
    return fmt_str != nullptr ? std::string(fmt_str) : std::string{};
}
} // namespace fmt
#else
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#endif

#include "bine/base.h"
#include "bine/frontend.h"

#ifndef BINE_FIXED_WIDTH_TYPES_DEFINED
#define BINE_FIXED_WIDTH_TYPES_DEFINED

using f32 = float;
using f64 = double;
using s64 = std::int64_t;
using s32 = std::int32_t;
using s16 = std::int16_t;
using s8 = std::int8_t;
using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u16 = std::uint16_t;
using u8 = std::uint8_t;
using u128 = std::array<u64, 2>;

using PAddr = std::uintptr_t;
using VAddr = std::uintptr_t;

#define PS4_SYSV_ABI __attribute__((sysv_abi))

constexpr unsigned long long operator""_KB(unsigned long long n) {
    return n * 1024ULL;
}
constexpr unsigned long long operator""_MB(unsigned long long n) {
    return n * 1024ULL * 1024ULL;
}
constexpr unsigned long long operator""_GB(unsigned long long n) {
    return n * 1024ULL * 1024ULL * 1024ULL;
}

#endif // BINE_FIXED_WIDTH_TYPES_DEFINED

namespace BinePs4 {

inline constinit std::atomic<const BineCoreApi*> g_core_api{nullptr};
inline constinit std::atomic<const BineGuestMemoryOps*> g_guest_memory{nullptr};
inline constinit std::atomic<const BineGameHints*> g_game_hints{nullptr};
inline constinit std::atomic<const BineModHostOps*> g_mod_host{nullptr};
inline constinit std::atomic<const BineRuntimeServices*> g_runtime_services{nullptr};
inline constinit std::atomic<const BineCoherenceOps*> g_coherence_ops{nullptr};
inline constinit std::atomic<const BineTelemetryOps*> g_telemetry_ops{nullptr};
inline constinit std::atomic<const BineSettingsOps*> g_settings_ops{nullptr};
inline constinit std::atomic<const BineReadyOps*> g_ready_ops{nullptr};
inline constinit std::atomic<const BineGameVkDirectOps*> g_game_vk_ops{nullptr};
inline constinit std::atomic<const BineRenderHostOps*> g_render_ops{nullptr};
inline constinit std::atomic<const BineGpuHostApi*> g_gpu_host{nullptr};
inline constinit std::atomic<const BinePs4RuntimeOps*> g_ps4_runtime_ops{nullptr};
inline constinit std::atomic<const BineFrontendUiHooks*> g_frontend_ui_hooks{nullptr};

inline void RegisterFrontendUiHooks(const BineFrontendUiHooks* hooks) noexcept {
    if (hooks) {
        g_frontend_ui_hooks.store(hooks, std::memory_order_release);
    }
}

inline void SetCoreApi(const BineCoreApi* api) noexcept {
    g_core_api.store(api, std::memory_order_release);
    if (api && api->struct_size >= sizeof(BineCoreApi)) {
        if (api->coherence_ops) g_coherence_ops.store(api->coherence_ops, std::memory_order_release);
        if (api->telemetry_ops) g_telemetry_ops.store(api->telemetry_ops, std::memory_order_release);
        if (api->settings_ops) g_settings_ops.store(api->settings_ops, std::memory_order_release);
        if (api->ready_ops) g_ready_ops.store(api->ready_ops, std::memory_order_release);
        if (api->game_vk_ops) g_game_vk_ops.store(api->game_vk_ops, std::memory_order_release);
        if (api->render_ops) g_render_ops.store(api->render_ops, std::memory_order_release);
        if (api->gpu_host) g_gpu_host.store(api->gpu_host, std::memory_order_release);
        if (api->ps4_runtime_ops) {
            g_ps4_runtime_ops.store(api->ps4_runtime_ops, std::memory_order_release);
        }
    }
}

[[nodiscard]] inline const BineCoreApi* CoreApi() noexcept {
    return g_core_api.load(std::memory_order_acquire);
}

inline void RegisterFrontendTables(const BineGuestMemoryOps* mem, const BineGameHints* hints,
                                   const BineModHostOps* mods,
                                   const BineRuntimeServices* svc) noexcept {
    if (mem) {
        g_guest_memory.store(mem, std::memory_order_release);
    }
    if (hints) {
        g_game_hints.store(hints, std::memory_order_release);
    }
    if (mods) {
        g_mod_host.store(mods, std::memory_order_release);
    }
    if (svc) {
        g_runtime_services.store(svc, std::memory_order_release);
    }
}

[[nodiscard]] inline const BineEnvOps* EnvOps() noexcept {
    const BineCoreApi* api = CoreApi();
    return api ? api->env_ops : nullptr;
}

[[nodiscard]] inline uint32_t SpirvHeaderMagic() noexcept {
    const BineCoreApi* api = CoreApi();
    return (api != nullptr && api->struct_size >= sizeof(BineCoreApi) &&
            api->spirv_header_magic != 0u)
               ? api->spirv_header_magic
               : 0x07230203u;
}

[[nodiscard]] inline uint32_t Pm4Type3Base() noexcept {
    const BineCoreApi* api = CoreApi();
    return (api != nullptr && api->struct_size >= sizeof(BineCoreApi) && api->pm4_type3_base != 0u)
               ? api->pm4_type3_base
               : 0xC0000000u;
}

[[nodiscard]] inline uint64_t OrbisVAddrMask() noexcept {
    const BineCoreApi* api = CoreApi();
    return (api != nullptr && api->struct_size >= sizeof(BineCoreApi) &&
            api->orbis_vaddr_mask != 0ull)
               ? api->orbis_vaddr_mask
               : 0x0000FFFFFFFFFFFFull;
}

[[nodiscard]] inline bool FallbackShouldLog(BineLogLevel level) noexcept {
    static const uint32_t threshold = []() -> uint32_t {
        const char* env = std::getenv("BB_GPU_LOG");
        if (!env || !*env) {
            return BINE_LOG_WARN;
        }
        struct Entry {
            const char* name;
            uint32_t lvl;
        };
        static constexpr Entry kTable[] = {
            {"trace", BINE_LOG_TRACE},       {"debug", BINE_LOG_DEBUG},
            {"info", BINE_LOG_INFO},         {"warning", BINE_LOG_WARN},
            {"warn", BINE_LOG_WARN},         {"error", BINE_LOG_ERROR},
            {"critical", BINE_LOG_CRITICAL},
        };
        for (const auto& e : kTable) {
            if (std::strcmp(env, e.name) == 0) {
                return e.lvl;
            }
        }
        return BINE_LOG_OFF;
    }();
    return static_cast<uint32_t>(level) >= threshold;
}

[[nodiscard]] inline bool ShouldLog(BineLogLevel level) noexcept {
    const BineCoreApi* api = CoreApi();
    if (api && api->log_sink && api->log_sink->should_log) {
        return api->log_sink->should_log(api->log_sink->user_data, static_cast<uint32_t>(level)) !=
               0;
    }
    return FallbackShouldLog(level);
}

inline void WriteLog(BineLogLevel level, const char* category, const char* file, int line,
                     std::string&& message) noexcept {
    const BineCoreApi* api = CoreApi();
    if (api && api->log_sink && api->log_sink->write) {
        api->log_sink->write(api->log_sink->user_data, static_cast<uint32_t>(level), category, file,
                             static_cast<uint32_t>(line), message.c_str());
        return;
    }
    if (api && api->log_message) {
        api->log_message(static_cast<uint32_t>(level), category, file, static_cast<uint32_t>(line),
                         message.c_str());
        return;
    }
    static constexpr const char* kLevelNames[] = {"Trace", "Debug", "Info",
                                                  "Warning", "Error", "Critical", "Off"};
    const uint32_t idx = static_cast<uint32_t>(level) < 7u ? static_cast<uint32_t>(level) : 3u;
    std::fprintf(stderr, "gpu %s (%s): %s [%s:%d]\n", kLevelNames[idx], category ? category : "Core",
                 message.c_str(), file ? file : "?", line);
}

[[noreturn]] inline void FailImpl() noexcept {
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(23);
}

} // namespace BinePs4

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
extern "C" __attribute__((weak)) const char* bb_env_cached_lookup(const char* name);
extern "C" __attribute__((weak)) uint32_t bb_env_cache_epoch_lookup(void);
#else
extern "C" const char* bb_env_cached_lookup(const char* name);
extern "C" uint32_t bb_env_cache_epoch_lookup(void);
#endif

#ifndef BINE_BB_ENV_EPOCH_DEFINED
#define BINE_BB_ENV_EPOCH_DEFINED 1
static inline uint32_t bb_env_cache_epoch(void) {
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    return bb_env_cache_epoch_lookup != nullptr ? bb_env_cache_epoch_lookup() : 0u;
#else
    return bb_env_cache_epoch_lookup();
#endif
}
#endif

#ifndef BINE_BB_ENV_CORE_HELPERS_DEFINED
#define BINE_BB_ENV_CORE_HELPERS_DEFINED

static inline const char* bb_env(const char* name) {
    if (const BineEnvOps* ops = BinePs4::EnvOps()) {
        return bine_env_get(ops, name);
    }
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    if (bb_env_cached_lookup != nullptr) {
        return bb_env_cached_lookup(name);
    }
    return bine_env_get(nullptr, name);
#else
    return bb_env_cached_lookup(name);
#endif
}

static inline int bb_env_on(const char* name) {
    const char* v = bb_env(name);
    return v != nullptr && v[0] == '1';
}

static inline int bb_env_off(const char* name) {
    const char* v = bb_env(name);
    return v != nullptr && v[0] == '0';
}

static inline int bb_cpu_deck_opt(void) {
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) {
        on = !bb_env_off("BB_CPU_DECK_OPT");
    }
    return on;
}

#endif // BINE_BB_ENV_CORE_HELPERS_DEFINED

#ifndef BINE_BB_ENV_NUM_HELPERS_DEFINED
#define BINE_BB_ENV_NUM_HELPERS_DEFINED

static inline long long bb_env_int(const char* name, long long fallback) {
    if (const BineEnvOps* ops = BinePs4::EnvOps()) {
        return static_cast<long long>(bine_env_int(ops, name, fallback));
    }
    const char* v = bb_env(name);
    if (!v || !v[0]) {
        return fallback;
    }
    const int hex = v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
    return std::strtoll(v, nullptr, hex ? 16 : 10);
}

static inline double bb_env_float(const char* name, double fallback) {
    if (const BineEnvOps* ops = BinePs4::EnvOps()) {
        return bine_env_float(ops, name, fallback);
    }
    const char* v = bb_env(name);
    return (v && v[0]) ? std::strtod(v, nullptr) : fallback;
}

#endif // BINE_BB_ENV_NUM_HELPERS_DEFINED

#ifndef BINE_LOG_MACROS_DEFINED
#define BINE_LOG_MACROS_DEFINED

#define LOG_GENERIC(log_class, log_level, fmt_str, ...)                                            \
    do {                                                                                           \
        if (::BinePs4::ShouldLog(log_level)) {                                                     \
            ::BinePs4::WriteLog(log_level, log_class, __FILE__, __LINE__,                          \
                                fmt::format(fmt_str __VA_OPT__(, ) __VA_ARGS__));                  \
        }                                                                                          \
    } while (false)

#define LOG_TRACE(cls, ...) LOG_GENERIC(#cls, BINE_LOG_TRACE, __VA_ARGS__)
#define LOG_DEBUG(cls, ...) LOG_GENERIC(#cls, BINE_LOG_DEBUG, __VA_ARGS__)
#define LOG_INFO(cls, ...) LOG_GENERIC(#cls, BINE_LOG_INFO, __VA_ARGS__)
#define LOG_WARNING(cls, ...) LOG_GENERIC(#cls, BINE_LOG_WARN, __VA_ARGS__)
#define LOG_ERROR(cls, ...) LOG_GENERIC(#cls, BINE_LOG_ERROR, __VA_ARGS__)
#define LOG_CRITICAL(cls, ...) LOG_GENERIC(#cls, BINE_LOG_CRITICAL, __VA_ARGS__)

#endif // BINE_LOG_MACROS_DEFINED

#ifndef BINE_ASSERT_MACROS_DEFINED
#define BINE_ASSERT_MACROS_DEFINED

#define ASSERT(cond)                                                                               \
    do {                                                                                           \
        if (cond) [[likely]] {                                                                     \
        } else {                                                                                   \
            LOG_CRITICAL(Debug, "Assertion Failed! ({})", #cond);                                  \
            ::BinePs4::FailImpl();                                                                 \
        }                                                                                          \
    } while (false)

#define ASSERT_MSG(cond, ...)                                                                      \
    do {                                                                                           \
        if (cond) [[likely]] {                                                                     \
        } else {                                                                                   \
            LOG_CRITICAL(Debug, "Assertion Failed!\n" __VA_ARGS__);                                \
            ::BinePs4::FailImpl();                                                                 \
        }                                                                                          \
    } while (false)

#define UNREACHABLE()                                                                              \
    do {                                                                                           \
        LOG_CRITICAL(Debug, "Unreachable code!");                                                  \
        ::BinePs4::FailImpl();                                                                     \
    } while (false)

#define UNREACHABLE_MSG(...)                                                                       \
    do {                                                                                           \
        LOG_CRITICAL(Debug, "Unreachable code!\n" __VA_ARGS__);                                    \
        ::BinePs4::FailImpl();                                                                     \
    } while (false)

#define DEBUG_ASSERT(cond) ((void)0)
#define DEBUG_ASSERT_MSG(cond, ...) ((void)0)

#define UNIMPLEMENTED() ASSERT_MSG(false, "Unimplemented")
#define UNIMPLEMENTED_MSG(...) ASSERT_MSG(false, __VA_ARGS__)
#define UNIMPLEMENTED_IF(cond) ASSERT_MSG(!(cond), "Unimplemented")
#define UNIMPLEMENTED_IF_MSG(cond, ...) ASSERT_MSG(!(cond), __VA_ARGS__)

#define ASSERT_OR_EXECUTE(cond, otherwise)                                                         \
    do {                                                                                           \
        if (!(cond)) [[unlikely]] {                                                                \
            LOG_CRITICAL(Debug, "Assertion Failed! ({})", #cond);                                  \
            ::BinePs4::FailImpl();                                                                 \
            otherwise                                                                              \
        }                                                                                          \
    } while (false)

#define ASSERT_OR_EXECUTE_MSG(cond, otherwise, ...)                                                \
    do {                                                                                           \
        if (!(cond)) [[unlikely]] {                                                                \
            LOG_CRITICAL(Debug, "Assertion Failed!\n" __VA_ARGS__);                                \
            ::BinePs4::FailImpl();                                                                 \
            otherwise                                                                              \
        }                                                                                          \
    } while (false)

#endif // BINE_ASSERT_MACROS_DEFINED

#ifndef BINE_TIME_DEFINED
#define BINE_TIME_DEFINED

namespace BbTime {

inline s64 WallSeconds() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::seconds>(now).count();
}

inline s64 MonotonicMs() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

inline double MillisecondsSince(std::chrono::steady_clock::time_point start) {
    const auto delta = std::chrono::steady_clock::now() - start;
    return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(delta).count();
}

} // namespace BbTime

#include "platform/ps4_host_bridge.h"

namespace BinePs4 {

[[nodiscard]] inline const BineRuntimeServices* HostRuntimeServices() noexcept {
    return g_runtime_services.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineModHostOps* HostMods() noexcept {
    return g_mod_host.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineGameHints* HostGameHints() noexcept {
    return g_game_hints.load(std::memory_order_acquire);
}
[[nodiscard]] inline const BineGuestMemoryOps* HostGuestMemory() noexcept {
    return g_guest_memory.load(std::memory_order_acquire);
}

} // namespace BinePs4

#endif // BINE_TIME_DEFINED

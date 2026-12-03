// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Game profiles: what the translator knows about one game, kept out of its core.
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bine/base.h"
#include "bine/frontend.h"
#include "platform/ps4_common.h"

namespace Game {

/// Guest addresses [begin, end).
struct CodeRange {
    std::uint64_t begin = 0, end = 0;
};

/// A function of the game a mod may hook by name (`hook("bloodborne.analog_getter", f)`).
struct NamedCode {
    const char* name = nullptr;
    const char* signature = nullptr;
};

/// Non-overwriting `BB_*` environment default seeded by `Game::Select` before renderer startup.
struct EnvDefault {
    const char* name = nullptr;
    const char* value = nullptr;
};

/// A host shader that runs instead of a captured program, by its GCN program hash.
struct ReplacementShader {
    std::uint64_t pgm_hash = 0;
    const char* env = nullptr;
    const char* name = nullptr;
    const std::uint32_t* spirv = nullptr;
    std::size_t spirv_words = 0;
    std::size_t expected_buffers = 0;
    const char* verify_env = nullptr;
    const std::uint32_t* verify_spirv = nullptr;
    std::size_t verify_words = 0;
};

/// What the core offers a profile's hooks.
struct CoreServices {
    void (*fresh_range)(std::uint64_t address, std::uint64_t size) = nullptr;
    void (*dead_range)(std::uint64_t address, std::uint64_t size) = nullptr;
    void (*live_range)(std::uint64_t address, std::uint64_t size) = nullptr;
};

struct Profile {
    const char* name = nullptr;
    std::span<const char* const> serials{};
    void (*install_hooks)(const CoreServices& services) = nullptr;
    std::span<const CodeRange> dynamic_writers{};
    std::uint64_t buffer_copy_shader = 0;
    bool shader_v2_compute = true;
    std::span<const ReplacementShader> replacement_shaders{};
    bool camera_aspect = false;
    std::uint64_t host_only_allocations = 0;
    bool display_fsr1 = false;
    bool display_bgra = false;
    bool indirect_draw_guard = true;
    bool (*dcc_rt_allowed)(std::uint32_t width, std::uint32_t height) = nullptr;
    std::optional<bool> v2_defer_lane_select{};
    std::optional<bool> v2_lane_regions{};
    std::span<const NamedCode> mod_functions{};
    std::span<const EnvDefault> env_defaults{};
};

void Select(const char* serial);

/// The active profile, or nullptr (an unknown game, or BB_GAME_PROFILE=none).
const Profile* Active();

/// Fills a C99 `BineGameHints` descriptor from the currently active profile.
void FillGameHints(BineGameHints& out_hints, const char* title_id = nullptr);

inline std::uint64_t BufferCopyShader() {
    const Profile* profile = Active();
    return profile ? profile->buffer_copy_shader : 0;
}

inline bool ShaderV2Compute() {
    const Profile* profile = Active();
    return profile == nullptr || profile->shader_v2_compute;
}

inline bool IndirectDrawGuard() {
    const Profile* profile = Active();
    return !profile || profile->indirect_draw_guard;
}

inline bool DccRtAllowed(std::uint32_t width, std::uint32_t height) {
    const Profile* profile = Active();
    return !profile || !profile->dcc_rt_allowed || profile->dcc_rt_allowed(width, height);
}

inline int EnvSwitch(const char* name) {
    const char* v = bb_env(name);
    return v == nullptr ? -1 : (v[0] == '1' ? 1 : 0);
}

inline bool V2DeferLaneSelect() {
    static std::atomic<std::uint64_t> cached{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached.load(std::memory_order_acquire);
    int env = 0;
    if ((cur >> 32) == (std::uint64_t(ep) ^ 0x80000000ull)) {
        env = static_cast<int>(static_cast<std::int32_t>(cur & 0xFFFFFFFFu));
    } else {
        env = EnvSwitch("BB_V2_DEFER_LANE_SELECT");
        cached.store(((std::uint64_t(ep) ^ 0x80000000ull) << 32) |
                         static_cast<std::uint32_t>(static_cast<std::int32_t>(env)),
                     std::memory_order_release);
    }
    if (env >= 0) {
        return env != 0;
    }
    const Profile* profile = Active();
    return !profile || profile->v2_defer_lane_select.value_or(true);
}

inline bool V2LaneRegions() {
    static std::atomic<std::uint64_t> cached{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached.load(std::memory_order_acquire);
    int env = 0;
    if ((cur >> 32) == (std::uint64_t(ep) ^ 0x80000000ull)) {
        env = static_cast<int>(static_cast<std::int32_t>(cur & 0xFFFFFFFFu));
    } else {
        env = EnvSwitch("BB_V2_LANE_REGIONS");
        cached.store(((std::uint64_t(ep) ^ 0x80000000ull) << 32) |
                         static_cast<std::uint32_t>(static_cast<std::int32_t>(env)),
                     std::memory_order_release);
    }
    if (env >= 0) {
        return env != 0;
    }
    const Profile* profile = Active();
    return !profile || profile->v2_lane_regions.value_or(true);
}

inline bool V2AccessWords() {
    static std::atomic<std::uint64_t> cached{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached.load(std::memory_order_acquire);
    if ((cur >> 32) == (std::uint64_t(ep) ^ 0x80000000ull)) {
        return (cur & 1u) != 0u;
    }
    const bool on = bb_env_on("BB_V2_ACCESS_WORDS") != 0;
    cached.store(((std::uint64_t(ep) ^ 0x80000000ull) << 32) | (on ? 1ull : 0ull),
                 std::memory_order_release);
    return on;
}

inline bool V2ExportF16Direct() {
    static std::atomic<std::uint64_t> cached{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached.load(std::memory_order_acquire);
    if ((cur >> 32) == (std::uint64_t(ep) ^ 0x80000000ull)) {
        return (cur & 1u) != 0u;
    }
    const bool on = bb_env_on("BB_V2_EXPORT_F16_DIRECT") != 0;
    cached.store(((std::uint64_t(ep) ^ 0x80000000ull) << 32) | (on ? 1ull : 0ull),
                 std::memory_order_release);
    return on;
}

bool IsDynamicWriter(std::uint64_t guest_rip);

inline bool CameraAspect() {
    const Profile* profile = Active();
    return profile && profile->camera_aspect;
}

} // namespace Game

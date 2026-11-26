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
#include "common/game_profile_file.h"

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
    std::span<const char* const> serials;
    void (*install_hooks)(const CoreServices& services) = nullptr;
    std::span<const CodeRange> dynamic_writers;
    std::uint64_t buffer_copy_shader = 0;
    bool shader_v2_compute = true;
    std::span<const ReplacementShader> replacement_shaders;
    bool camera_aspect = false;
    std::uint64_t host_only_allocations = 0;
    bool display_fsr1 = false;
    bool display_bgra = false;
    bool indirect_draw_guard = true;
    std::optional<bool> v2_defer_lane_select;
    std::optional<bool> v2_lane_regions;
    std::span<const NamedCode> mod_functions;
};

using ProfileValueType = BineKnowledge::ProfileValueType;
using ProfileValue = BineKnowledge::ProfileValue;

inline const ProfileValue* Lookup(std::string_view key) {
    return BineKnowledge::Lookup(key);
}

inline bool ResolveShaderAlias(std::string_view name, std::string_view stage, std::uint64_t& hash) {
    return BineKnowledge::ResolveShaderAlias(name, stage, hash);
}

inline void LoadKnowledge(const char* serial, const char* profile_name) {
    BineKnowledge::LoadKnowledge(serial, profile_name);
}

inline void ResetKnowledge() {
    BineKnowledge::ResetKnowledge();
}

inline bool LoadKnowledgeForTest(const char* folder, const char* serial, const char* profile_name) {
    return BineKnowledge::LoadKnowledgeForTest(folder, serial, profile_name);
}

/// Chooses the profile for the game by its TITLE_ID (bbgpu_init / ps4 frontend).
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

inline int EnvSwitch(const char* name) {
    return bine_env_get(nullptr, name) == nullptr ? -1 : (bine_env_on(nullptr, name) != 0 ? 1 : 0);
}

inline bool V2DeferLaneSelect() {
    static const int env = EnvSwitch("BB_V2_DEFER_LANE_SELECT");
    if (env >= 0) {
        return env != 0;
    }
    const Profile* profile = Active();
    return !profile || profile->v2_defer_lane_select.value_or(true);
}

inline bool V2LaneRegions() {
    static const int env = EnvSwitch("BB_V2_LANE_REGIONS");
    if (env >= 0) {
        return env != 0;
    }
    const Profile* profile = Active();
    return !profile || profile->v2_lane_regions.value_or(true);
}

inline bool V2AccessWords() {
    return bine_env_on(nullptr, "BB_V2_ACCESS_WORDS") != 0;
}

inline bool V2ExportF16Direct() {
    return bine_env_on(nullptr, "BB_V2_EXPORT_F16_DIRECT") != 0;
}

bool IsDynamicWriter(std::uint64_t guest_rip);

inline bool CameraAspect() {
    const Profile* profile = Active();
    return profile && profile->camera_aspect;
}

} // namespace Game

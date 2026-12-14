// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "game_profile.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Game {

// One per game (games/<game>.cpp).
extern const Profile BloodborneProfile;
extern const Profile InfamousProfile;

namespace {
constexpr std::array<const Profile*, 2> Profiles = {&BloodborneProfile, &InfamousProfile};
std::atomic<const Profile*> active{nullptr};
std::atomic<void (*)() noexcept> g_env_refresh_callback{nullptr};
std::string active_title_id;

std::vector<BineGuestCodeRange> g_hint_dynamic_writers;
std::vector<BineReplacementShaderDesc> g_hint_replacement_shaders;
std::vector<BineNamedCodeDesc> g_hint_mod_functions;

void InstallHooksBridge(const BineGameHookServices* services) {
    const Profile* profile = Active();
    if (!profile || !profile->install_hooks || !services) {
        return;
    }
    CoreServices core{};
    core.fresh_range = services->fresh_range;
    core.dead_range = services->dead_range;
    core.live_range = services->live_range;
    profile->install_hooks(core);
}

int IsDynamicWriterBridge(std::uint64_t guest_rip) {
    return IsDynamicWriter(guest_rip) ? 1 : 0;
}
} // namespace

void Select(const char* serial) {
    BinePs4::LoadKnowledge(nullptr, nullptr);
    active.store(nullptr, std::memory_order_release);
    active_title_id = serial ? serial : "";
    const char* env = bine_env_get(nullptr, "BB_GAME_PROFILE");
    if (env && std::strcmp(env, "none") == 0) {
        std::printf("Game profile: none (BB_GAME_PROFILE=none): the game runs as an unknown one\n");
        BinePs4::LoadKnowledge(serial, nullptr);
        if (auto* const cb = g_env_refresh_callback.load(std::memory_order_acquire); cb != nullptr) {
            cb();
        }
        return;
    }
    const Profile* chosen = nullptr;
    for (const Profile* profile : Profiles) {
        const bool match = serial && std::ranges::any_of(profile->serials, [&](const char* s) {
                               return std::strcmp(s, serial) == 0;
                           });
        if (match) {
            chosen = profile;
            break;
        }
    }
    if (chosen != nullptr) {
        if (!chosen->env_defaults.empty()) {
            std::vector<BbEnvReadyPreset> effective_defs;
            effective_defs.reserve(chosen->env_defaults.size());
            const char* const zero_cp_alias = bb_env("BB_ZERO_CP");
            const bool has_zero_cp_alias = (zero_cp_alias != nullptr && zero_cp_alias[0] != '\0');
            for (const EnvDefault& def : chosen->env_defaults) {
                if (has_zero_cp_alias && def.name != nullptr &&
                    std::strcmp(def.name, "BB_ZERO_CP_ASSEMBLER") == 0) {
                    continue;
                }
                effective_defs.push_back({def.name, def.value});
            }
            bb_env_apply_defaults(effective_defs.data(), effective_defs.size());
        }
        active.store(chosen, std::memory_order_release);
        std::printf("Game profile: %s (%s)\n", chosen->name, serial);
    } else {
        std::printf("Game profile: none for %s: the generic paths only\n", serial ? serial : "?");
    }
    BinePs4::LoadKnowledge(serial, chosen ? chosen->name : nullptr);
    if (auto* const cb = g_env_refresh_callback.load(std::memory_order_acquire); cb != nullptr) {
        cb();
    }
}

void RegisterEnvRefreshCallback(void (*callback)() noexcept) noexcept {
    g_env_refresh_callback.store(callback, std::memory_order_release);
}

const Profile* Active() {
    return active.load(std::memory_order_acquire);
}

bool IsDynamicWriter(std::uint64_t guest_rip) {
    const Profile* profile = Active();
    return profile && std::ranges::any_of(profile->dynamic_writers, [&](const CodeRange& r) {
               return guest_rip >= r.begin && guest_rip < r.end;
           });
}

void FillGameHints(BineGameHints& out_hints, const char* title_id) {
    bine_game_hints_init(&out_hints);
    const char* effective_title = (title_id && title_id[0]) ? title_id : active_title_id.c_str();
    if (effective_title && effective_title[0]) {
        std::snprintf(out_hints.title_id, sizeof(out_hints.title_id), "%s", effective_title);
    }
    const Profile* profile = Active();
    if (!profile) {
        out_hints.flags = BINE_HINT_SHADER_V2_COMPUTE | BINE_HINT_INDIRECT_DRAW_GUARD;
        return;
    }
    if (profile->name) {
        std::snprintf(out_hints.profile_name, sizeof(out_hints.profile_name), "%s", profile->name);
    }
    out_hints.flags = BINE_HINT_ACTIVE;
    if (profile->shader_v2_compute) {
        out_hints.flags |= BINE_HINT_SHADER_V2_COMPUTE;
    }
    if (profile->camera_aspect) {
        out_hints.flags |= BINE_HINT_CAMERA_ASPECT;
    }
    if (profile->display_fsr1) {
        out_hints.flags |= BINE_HINT_DISPLAY_FSR1;
    }
    if (profile->display_bgra) {
        out_hints.flags |= BINE_HINT_DISPLAY_BGRA;
    }
    if (profile->indirect_draw_guard) {
        out_hints.flags |= BINE_HINT_INDIRECT_DRAW_GUARD;
    }
    if (profile->v2_defer_lane_select.has_value()) {
        out_hints.flags |= BINE_HINT_HAS_V2_DEFER_LANE_SEL;
        if (*profile->v2_defer_lane_select) {
            out_hints.flags |= BINE_HINT_V2_DEFER_LANE_SELECT;
        }
    }
    if (profile->v2_lane_regions.has_value()) {
        out_hints.flags |= BINE_HINT_HAS_V2_LANE_REGIONS;
        if (*profile->v2_lane_regions) {
            out_hints.flags |= BINE_HINT_V2_LANE_REGIONS;
        }
    }
    out_hints.buffer_copy_shader = profile->buffer_copy_shader;
    out_hints.host_only_allocations = profile->host_only_allocations;

    g_hint_dynamic_writers.clear();
    g_hint_dynamic_writers.reserve(profile->dynamic_writers.size());
    for (const CodeRange& r : profile->dynamic_writers) {
        g_hint_dynamic_writers.push_back({r.begin, r.end});
    }
    out_hints.dynamic_writers =
        g_hint_dynamic_writers.empty() ? nullptr : g_hint_dynamic_writers.data();
    out_hints.dynamic_writer_count = static_cast<uint32_t>(g_hint_dynamic_writers.size());

    g_hint_replacement_shaders.clear();
    g_hint_replacement_shaders.reserve(profile->replacement_shaders.size());
    for (const ReplacementShader& s : profile->replacement_shaders) {
        BineReplacementShaderDesc desc{};
        desc.pgm_hash = s.pgm_hash;
        desc.env = s.env;
        desc.name = s.name;
        desc.spirv = s.spirv;
        desc.spirv_words = static_cast<uint64_t>(s.spirv_words);
        desc.expected_buffers = static_cast<uint64_t>(s.expected_buffers);
        desc.verify_env = s.verify_env;
        desc.verify_spirv = s.verify_spirv;
        desc.verify_words = static_cast<uint64_t>(s.verify_words);
        g_hint_replacement_shaders.push_back(desc);
    }
    out_hints.replacement_shaders =
        g_hint_replacement_shaders.empty() ? nullptr : g_hint_replacement_shaders.data();
    out_hints.replacement_shader_count = static_cast<uint32_t>(g_hint_replacement_shaders.size());

    g_hint_mod_functions.clear();
    g_hint_mod_functions.reserve(profile->mod_functions.size());
    for (const NamedCode& n : profile->mod_functions) {
        g_hint_mod_functions.push_back({n.name, n.signature});
    }
    out_hints.mod_functions = g_hint_mod_functions.empty() ? nullptr : g_hint_mod_functions.data();
    out_hints.mod_function_count = static_cast<uint32_t>(g_hint_mod_functions.size());

    out_hints.install_hooks = profile->install_hooks ? InstallHooksBridge : nullptr;
    out_hints.is_dynamic_writer = IsDynamicWriterBridge;
}

} // namespace Game

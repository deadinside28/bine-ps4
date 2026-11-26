// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine game knowledge profiles: TOML parser and lookup decoupled from gpu/games/.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace BineKnowledge {

/// One value of a game's knowledge profile (profiles/<game>.toml, docs/MODDING.md).
enum class ProfileValueType : std::uint8_t {
    None,
    String,
    Integer,
    Float,
    Boolean,
    Array,
    Table,
};

struct ProfileValue {
    ProfileValueType type = ProfileValueType::None;
    std::string text;
    std::int64_t integer = 0;
    double number = 0.0;
    bool boolean = false;
    std::vector<ProfileValue> array;
    /// Order kept: files are small, and a profile reads better in its own order.
    std::vector<std::pair<std::string, ProfileValue>> table;

    /// A field of a table, or null.
    [[nodiscard]] const ProfileValue* Field(std::string_view name) const;
};

/// The value at a dotted key (`render.player_vs`) of the active game's knowledge profile, or null.
[[nodiscard]] const ProfileValue* Lookup(std::string_view key);

/// The program hash for a mod's shader alias: `name` is `grass` (or `grass.vs`), `stage` is `vs`
/// or `ps`; looks up `render.grass_vs`.
bool ResolveShaderAlias(std::string_view name, std::string_view stage, std::uint64_t& hash);

/// Loads the knowledge profile for the game into the active knowledge store.
void LoadKnowledge(const char* serial, const char* profile_name);

/// Forgets the loaded knowledge profile.
void ResetKnowledge();

/// Test seam: one folder only, no BB_GAME_PROFILES_DIR and no default folders.
bool LoadKnowledgeForTest(const char* folder, const char* serial, const char* profile_name);

} // namespace BineKnowledge

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: user data directory registry (configured via BB_GPU_USER_DIR, defaulting to ./user).
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace Common::FS {

enum class PathType : std::uint8_t {
    UserDir = 0,
    CacheDir = 1,
    ShaderDir = 2,
    LogDir = 3,
    ScreenshotsDir = 4,
    CapturesDir = 5,
    TempDataDir = 6,
    GameDataDir = 7,
    MetaDataDir = 8,
    PatchesDir = 9,
    CheatsDir = 10,
    SysModuleDir = 11,
    CustomModulesDir = 12,
    CustomConfigs = 13,
    CustomTrophy = 14,
    TrophyDir = 15,
    DownloadDir = 16,
    FontsDir = 17,
    HomeDir = 18,
};

[[nodiscard]] std::optional<std::filesystem::path> FindGameByID(
    const std::filesystem::path& root_dir, const std::string& game_id, int max_depth);

[[nodiscard]] std::string PathToUTF8String(const std::filesystem::path& path);

[[nodiscard]] std::string GetUserPathString(PathType path_kind);
[[nodiscard]] const std::filesystem::path& GetUserPath(PathType path_kind);
void SetUserPath(PathType path_kind, const std::filesystem::path& target_dir);

} // namespace Common::FS

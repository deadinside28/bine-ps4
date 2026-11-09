// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: where the GPU library keeps its files: BB_GPU_USER_DIR (run.sh points it at the
// port's user folder), else ./user. A folder is created the first time it is asked for.
#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace Common::FS {

enum class PathType {
    UserDir,
    LogDir,
    ScreenshotsDir,
    ShaderDir,
    TempDataDir,
    GameDataDir,
    SysModuleDir,
    DownloadDir,
    CapturesDir,
    CheatsDir,
    PatchesDir,
    MetaDataDir,
    CustomTrophy,
    CustomConfigs,
    CacheDir,
    FontsDir,
    TrophyDir,
    HomeDir,
    CustomModulesDir,
};

/// Not empty and not longer than the system allows.
[[nodiscard]] bool ValidatePath(const std::filesystem::path& bine_path);
[[nodiscard]] std::string PathToUTF8String(const std::filesystem::path& bine_path);

/// The folder of `type` (created now if it is not there).
[[nodiscard]] const std::filesystem::path& GetUserPath(PathType bine_type);
[[nodiscard]] std::string GetUserPathString(PathType bine_type);
/// Points `type` at another existing folder.
void SetUserPath(PathType bine_type, const std::filesystem::path& bine_path);

/// The eboot.bin of an unpacked game `game_id` (folder name) under `dir`, `max_depth` levels down.
[[nodiscard]] std::optional<std::filesystem::path> FindGameByID(const std::filesystem::path& bine_dir,
                                                                const std::string& bine_gameId,
                                                                int bine_maxDepth);

} // namespace Common::FS

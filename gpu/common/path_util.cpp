// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "common/path_util.h"

#include <array>
#include <mutex>
#include <string_view>

#include "common/logging/log.h"
#include "shim/bb_env.h"

namespace Common::FS {
namespace fs = std::filesystem;

namespace {

constexpr std::size_t kPathTypeCount = 19;

constexpr std::string_view SubFolderFor(PathType kind) noexcept {
    switch (kind) {
    case PathType::UserDir:
        return "";
    case PathType::CacheDir:
        return "cache";
    case PathType::ShaderDir:
        return "shader";
    case PathType::LogDir:
        return "log";
    case PathType::ScreenshotsDir:
        return "screenshots";
    case PathType::CapturesDir:
        return "captures";
    case PathType::TempDataDir:
        return "temp";
    case PathType::GameDataDir:
        return "data";
    case PathType::MetaDataDir:
        return "game_data";
    case PathType::PatchesDir:
        return "patches";
    case PathType::CheatsDir:
        return "cheats";
    case PathType::SysModuleDir:
        return "sys_modules";
    case PathType::CustomModulesDir:
        return "custom_modules";
    case PathType::CustomConfigs:
        return "custom_configs";
    case PathType::CustomTrophy:
        return "custom_trophy";
    case PathType::TrophyDir:
        return "trophy";
    case PathType::DownloadDir:
        return "download";
    case PathType::FontsDir:
        return "fonts";
    case PathType::HomeDir:
        return "home";
    }
    return "";
}

struct UserPathStore {
    struct Entry {
        fs::path location;
        bool created = false;
    };

    std::mutex guard;
    std::array<Entry, kPathTypeCount> entries;

    UserPathStore() {
        const char* override_dir = bb_env("BB_GPU_USER_DIR");
        const fs::path base =
            (override_dir && *override_dir) ? fs::path{override_dir} : fs::current_path() / "user";
        for (std::size_t idx = 0; idx < kPathTypeCount; ++idx) {
            const auto sub = SubFolderFor(static_cast<PathType>(idx));
            entries[idx].location = sub.empty() ? base : (base / sub);
        }
    }
};

UserPathStore& PathStore() {
    static UserPathStore store;
    return store;
}

std::optional<fs::path> ProbeUnpackedTitle(const fs::path& dir, std::string_view marker_rel = {},
                                         std::string_view entry_rel = {}) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return std::nullopt;
    }
    if (marker_rel.empty() && entry_rel.empty()) {
        return dir;
    }
    if (!marker_rel.empty() && !fs::exists(dir / marker_rel, ec)) {
        return std::nullopt;
    }
    if (!entry_rel.empty()) {
        const fs::path entry = dir / entry_rel;
        if (!fs::exists(entry, ec)) {
            return std::nullopt;
        }
        return entry;
    }
    return dir;
}

} // namespace

std::string PathToUTF8String(const fs::path& path) {
    const auto utf8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
}

const fs::path& GetUserPath(PathType path_kind) {
    auto& store = PathStore();
    const auto slot = static_cast<std::size_t>(path_kind);
    std::scoped_lock lock{store.guard};
    auto& entry = store.entries[slot];
    if (!entry.created) {
        std::error_code ec;
        fs::create_directories(entry.location, ec);
        entry.created = true;
    }
    return entry.location;
}

std::string GetUserPathString(PathType path_kind) {
    return PathToUTF8String(GetUserPath(path_kind));
}

void SetUserPath(PathType path_kind, const fs::path& target_dir) {
    std::error_code ec;
    if (!fs::is_directory(target_dir, ec)) {
        LOG_ERROR(Common_Filesystem, "not a directory: {}", target_dir.string());
        return;
    }
    auto& store = PathStore();
    const auto slot = static_cast<std::size_t>(path_kind);
    std::scoped_lock lock{store.guard};
    store.entries[slot].location = target_dir;
    store.entries[slot].created = true;
}

std::optional<fs::path> FindGameByID(const fs::path& root_dir, const std::string& game_id,
                                     int max_depth) {
    if (max_depth < 0) {
        return std::nullopt;
    }
    if (root_dir.filename() == game_id) {
        if (auto match = ProbeUnpackedTitle(root_dir)) {
            return match;
        }
    }
    if (auto match = ProbeUnpackedTitle(root_dir / game_id)) {
        return match;
    }
    std::error_code ec;
    for (const auto& item : fs::directory_iterator(root_dir, ec)) {
        std::error_code item_ec;
        if (!item.is_directory(item_ec)) {
            continue;
        }
        if (auto match = FindGameByID(item.path(), game_id, max_depth - 1)) {
            return match;
        }
    }
    return std::nullopt;
}

} // namespace Common::FS

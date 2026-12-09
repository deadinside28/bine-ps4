// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter reading `BB_TEX_*` / `BB_MODS_DIR` / `BB_*USER_DIR` env vars
// and delegating DDS/PNG replacement loading, hashing, stem formatting, and hot-reload polling to
// `BineCore` via `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "textures/texture_replace.h"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <bine/gpu_resources_abi.h>

#include "common/assert.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "textures/image_info.h"

namespace VideoCore::TextureReplace {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

[[nodiscard]] std::filesystem::path ModsDir() {
    if (const char* dir = bb_env("BB_MODS_DIR"); dir && *dir) {
        return dir;
    }
    return UserDir() / "mods";
}

[[nodiscard]] bool ModTexturesAllowed(const std::filesystem::path& folder) {
    if (!BineHost::HasModHost()) {
        return true;
    }
    const std::string name = folder.filename().string();
    const int count = BineHost::ModsCount();
    for (int i = 0; i < count; ++i) {
        const char* mod_folder = BineHost::ModsFolder(i);
        if (!mod_folder || name != mod_folder) {
            continue;
        }
        return BineHost::ModsUsable(i) != 0 || BineHost::ModsLocked(i) != 0;
    }
    return true;
}

[[nodiscard]] std::vector<std::filesystem::path> BuildRoots() {
    std::vector<std::filesystem::path> roots;
    if (const char* dir = bb_env("BB_TEX_REPLACE_DIR"); dir && *dir) {
        roots.emplace_back(dir);
        return roots;
    }
    const std::filesystem::path mods = ModsDir();
    std::error_code ec;
    std::vector<std::filesystem::path> mod_dirs;
    for (std::filesystem::directory_iterator it{mods, ec}, end; !ec && it != end;
         it.increment(ec)) {
        if (it->is_directory(ec) && std::filesystem::is_directory(it->path() / "textures", ec) &&
            ModTexturesAllowed(it->path())) {
            mod_dirs.push_back(it->path() / "textures");
        }
    }
    std::sort(mod_dirs.begin(), mod_dirs.end());
    roots.insert(roots.end(), mod_dirs.begin(), mod_dirs.end());
    if (std::filesystem::is_directory(mods / "textures", ec)) {
        roots.push_back(mods / "textures");
    }
    return roots;
}

struct AdapterCache {
    std::once_flag once;
    const BineGpuResourcesApi* api{nullptr};
    std::mutex mutex;
    u64 cached_generation{0};
    std::unordered_map<std::string, std::shared_ptr<const ReplacedTexture>> textures;
};

AdapterCache& GetAdapterCache() {
    static AdapterCache cache;
    return cache;
}

const BineGpuResourcesApi* EnsureInitialized() {
    AdapterCache& cache = GetAdapterCache();
    std::call_once(cache.once, [&cache] {
        cache.api = RequireResourcesApi();
        const bool dump = bb_env_on("BB_TEX_DUMP") != 0;
        const char* replace = bb_env("BB_TEX_REPLACE");
        int32_t replace_mode = -1;
        if (replace && *replace) {
            replace_mode = bb_env_on("BB_TEX_REPLACE") ? 1 : 0;
        }

        const std::vector<std::filesystem::path> roots = BuildRoots();
        std::vector<std::string> root_strings;
        root_strings.reserve(roots.size());
        std::vector<const char*> root_ptrs;
        root_ptrs.reserve(roots.size());
        for (const auto& r : roots) {
            root_strings.push_back(r.string());
            root_ptrs.push_back(root_strings.back().c_str());
        }
        const char* empty_sentinel = nullptr;
        const std::string user_dir_str = UserDir().string();

        BineGpuTexReplaceConfig cfg{};
        bine_gpu_tex_replace_config_init(&cfg);
        cfg.replace_enabled = replace_mode;
        cfg.dump_enabled = dump ? 1u : 0u;
        cfg.user_dir = user_dir_str.c_str();
        cfg.roots = root_ptrs.empty() ? &empty_sentinel : root_ptrs.data();
        cfg.root_count = static_cast<uint32_t>(root_ptrs.size());

        const int32_t rc = cache.api->tex_replace_init(&cfg);
        ASSERT_MSG(rc == 0, "tex_replace_init failed ({})", rc);

        if (cache.api->tex_replace_is_enabled() != 0) {
            const bool apply_on =
                (replace_mode > 0) || (replace_mode < 0 && !roots.empty());
            std::printf("Texture replace: %s; %zu texture root%s%s\n",
                        apply_on ? "enabled" : "dumping only", roots.size(),
                        roots.size() == 1 ? "" : "s", roots.empty() ? "" : ":");
            for (const auto& root : roots) {
                std::printf("Texture replace:   %s\n", root.string().c_str());
            }
        }
    });
    return cache.api;
}

[[nodiscard]] BineGpuTexReplaceKey ToAbiKey(const Key& key) noexcept {
    BineGpuTexReplaceKey abi_key{};
    bine_gpu_tex_replace_key_init(&abi_key);
    abi_key.hash = key.hash;
    abi_key.format = key.format;
    abi_key.width = key.width;
    abi_key.height = key.height;
    return abi_key;
}

[[nodiscard]] std::shared_ptr<ReplacedTexture> MaterializeView(
    const BineGpuResourcesApi* api, const BineGpuReplacedTextureView& view) {
    if (view.levels == 0u || view.mips == nullptr) {
        if (view.handle != nullptr) {
            api->tex_replace_release_view(view.handle);
        }
        return {};
    }
    auto out = std::make_shared<ReplacedTexture>();
    out->format = static_cast<vk::Format>(view.format);
    out->width = view.width;
    out->height = view.height;
    out->levels = view.levels;
    out->bytes = view.total_bytes;
    out->from_png = view.from_png != 0u;
    if (view.path != nullptr) {
        out->path = view.path;
    }
    out->mips.reserve(view.levels);
    for (uint32_t i = 0u; i < view.levels; ++i) {
        const BineGpuReplacedMipSlice& slice = view.mips[i];
        if (slice.data != nullptr && slice.size > 0ull) {
            out->mips.emplace_back(slice.data, slice.data + static_cast<std::size_t>(slice.size));
        } else {
            out->mips.emplace_back();
        }
    }
    if (view.handle != nullptr) {
        api->tex_replace_release_view(view.handle);
    }
    return out;
}

} // namespace

std::filesystem::path UserDir() {
    if (const char* dir = bb_env("BB_GPU_USER_DIR"); dir && *dir) {
        return dir;
    }
    if (const char* dir = bb_env("BB_USER_DIR"); dir && *dir) {
        return dir;
    }
    return "user";
}

bool Enabled() {
    return EnsureInitialized()->tex_replace_is_enabled() != 0;
}

bool DumpEnabled() {
    return EnsureInitialized()->tex_replace_is_dump_enabled() != 0;
}

u64 Generation() {
    return EnsureInitialized()->tex_replace_generation();
}

std::string Key::Stem() const {
    const BineGpuResourcesApi* api = RequireResourcesApi();
    const BineGpuTexReplaceKey abi_key = ToAbiKey(*this);
    char stack_buf[128]{};
    const uint32_t needed =
        api->tex_replace_format_stem(&abi_key, stack_buf, static_cast<uint32_t>(sizeof(stack_buf)));
    if (needed < sizeof(stack_buf)) {
        return std::string{stack_buf, needed};
    }
    std::string out(needed, '\0');
    api->tex_replace_format_stem(&abi_key, out.data(), needed + 1u);
    return out;
}

Key MakeKey(const ImageInfo& info, const u8* guest) {
    const BineGpuResourcesApi* api = RequireResourcesApi();
    const auto& level0 = info.mips_layout[0];
    const uint8_t* ptr = (guest != nullptr && level0.size != 0u) ? (guest + level0.offset) : nullptr;
    BineGpuTexReplaceKey abi_key{};
    bine_gpu_tex_replace_key_init(&abi_key);
    api->tex_replace_make_key(static_cast<uint32_t>(info.pixel_format), info.size.width,
                              info.size.height, ptr, level0.size, &abi_key);
    Key key{};
    key.hash = abi_key.hash;
    key.format = abi_key.format;
    key.width = abi_key.width;
    key.height = abi_key.height;
    return key;
}

std::shared_ptr<const ReplacedTexture> Lookup(const Key& key) {
    const BineGpuResourcesApi* api = EnsureInitialized();
    if (api->tex_replace_is_enabled() == 0) {
        return {};
    }

    const std::string stem = key.Stem();
    AdapterCache& cache = GetAdapterCache();
    const u64 gen = api->tex_replace_generation();
    {
        std::scoped_lock lk{cache.mutex};
        if (cache.cached_generation != gen) {
            cache.textures.clear();
            cache.cached_generation = gen;
        } else if (const auto it = cache.textures.find(stem); it != cache.textures.end()) {
            return it->second;
        }
    }

    const BineGpuTexReplaceKey abi_key = ToAbiKey(key);
    BineGpuReplacedTextureView view{};
    bine_gpu_replaced_texture_view_init(&view);
    if (api->tex_replace_lookup(&abi_key, &view) == 0) {
        return {};
    }
    auto tex = MaterializeView(api, view);
    if (!tex) {
        return {};
    }

    {
        std::scoped_lock lk{cache.mutex};
        if (cache.cached_generation == gen) {
            cache.textures[stem] = tex;
        }
    }
    const std::filesystem::path file_path{tex->path};
    std::printf("Texture replace: found %s: %s %ux%u, %u level%s, %.1f MiB\n", stem.c_str(),
                file_path.filename().string().c_str(), tex->width, tex->height, tex->levels,
                tex->levels == 1 ? "" : "s", tex->bytes / 1048576.0);
    return tex;
}

void Poll(double now) {
    EnsureInitialized()->tex_replace_poll(now);
}

bool ShouldDump(const std::string& stem) {
    return EnsureInitialized()->tex_replace_should_dump(stem.c_str()) != 0;
}

void NoteRejected(const Key& key, const char* why) {
    const BineGpuResourcesApi* api = EnsureInitialized();
    const BineGpuTexReplaceKey abi_key = ToAbiKey(key);
    api->tex_replace_note_rejected(&abi_key, why);
}

std::shared_ptr<const ReplacedTexture> LoadTextureFile(const std::filesystem::path& path) {
    const BineGpuResourcesApi* api = RequireResourcesApi();
    BineGpuReplacedTextureView view{};
    bine_gpu_replaced_texture_view_init(&view);
    const std::string path_str = path.string();
    if (api->tex_replace_load_file(path_str.c_str(), &view) == 0) {
        return {};
    }
    return MaterializeView(api, view);
}

} // namespace VideoCore::TextureReplace

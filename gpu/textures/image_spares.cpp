// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter delegating background WDDM/VMA `ImageSpares` to `BineCore` via
// `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "textures/image_spares.h"

#include <cstdlib>
#include <filesystem>
#include <string>

#include <bine/gpu_resources_abi.h>

#include "common/elf_info.h"
#include "common/path_util.h"
#include "shim/bb_env.h"

namespace VideoCore::ImageSpares {

void Start(vk::Device device, VmaAllocator allocator, u64 budget) {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    if (bine_gpu_resources_api_usable(api) == 0 || !device || allocator == nullptr) {
        return;
    }

    BineGpuImageSparesConfig cfg{};
    bine_gpu_image_spares_config_init(&cfg);
    cfg.explicit_device = static_cast<BineGpuVkDevice>(static_cast<VkDevice>(device));
    cfg.explicit_allocator = reinterpret_cast<BineGpuVmaAllocator>(allocator);
    cfg.budget_bytes = budget;

    if (const char* mb_env = bb_env("BB_IMAGE_SPARES_MB"); mb_env && *mb_env) {
        cfg.spares_cap_bytes = std::strtoull(mb_env, nullptr, 10) << 20;
    }
    if (const char* on_env = bb_env("BB_IMAGE_SPARES"); on_env && *on_env) {
        cfg.enabled = (on_env[0] == '0') ? 0 : 1;
    } else {
        cfg.enabled = -1;
    }

    std::filesystem::path cache_path = Common::FS::GetUserPath(Common::FS::PathType::CacheDir);
    if (const auto serial = Common::ElfInfo::Instance().GameSerial(); !serial.empty()) {
        cache_path /= std::string{serial};
    }
    cache_path /= "image_shapes.txt";
    const std::string cache_str = cache_path.string();
    cfg.shapes_cache_file = cache_str.c_str();

    const char* seed_env = bb_env("BB_IMAGE_SHAPES");
    cfg.shapes_seed_file = (seed_env && *seed_env) ? seed_env : nullptr;

    (void)api->image_spares_start(nullptr, &cfg);
}

void Stop() {
    if (const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
        bine_gpu_resources_api_usable(api) != 0) {
        api->image_spares_stop();
    }
}

void Trim(vk::DeviceSize keep_bytes) {
    if (const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
        bine_gpu_resources_api_usable(api) != 0) {
        api->image_spares_trim(keep_bytes);
    }
}

} // namespace VideoCore::ImageSpares

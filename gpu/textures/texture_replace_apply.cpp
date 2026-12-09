// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Dump path for texture replacement: stages level 0 of a guest image into host memory and
// delegates DDS format validation and file serialization to `BineCore` via C99 ABI.
#include "textures/texture_replace.h"

#include <cstdio>
#include <string>

#include <bine/gpu_resources_abi.h>

#include "buffers/buffer.h"
#include "common/assert.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/image.h"
#include "vulkan/staging_pool.h"

namespace VideoCore::TextureReplace {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

[[nodiscard]] bool IsDumpable2DColor(const Image& img) noexcept {
    const auto& info = img.info;
    return info.guest_address != 0 && info.size.depth == 1u && info.resources.layers == 1u &&
           info.num_samples == 1u && !info.props.is_depth && !info.props.is_volume &&
           info.size.width != 0u && info.size.height != 0u &&
           img.backing->state.layout != vk::ImageLayout::eUndefined;
}

} // namespace

void ScheduleDump(Image& image, const Key& key, Vulkan::Runtime& runtime,
                  Vulkan::Scheduler& scheduler) {
    if (!DumpEnabled()) {
        return;
    }
    const BineGpuResourcesApi* api = RequireResourcesApi();
    const std::string stem = key.Stem();
    const vk::Format fmt = image.backing->image.image_ci.format;
    if (!IsDumpable2DColor(image)) {
        std::printf("Texture dump: skipped %s: not a 2D single-layer color image\n", stem.c_str());
        return;
    }

    const u32 width = image.info.size.width;
    const u32 height = image.info.size.height;
    uint32_t byte_len = 0u;
    if (api->tex_replace_is_dds_dumpable(static_cast<uint32_t>(fmt), width, height, &byte_len) ==
            0 ||
        byte_len == 0u) {
        std::printf("Texture dump: skipped %s: format %s is not written\n", stem.c_str(),
                    vk::to_string(fmt).c_str());
        return;
    }
    if (!ShouldDump(stem)) {
        return;
    }

    const auto staging =
        runtime.GetStagingPool().Request(byte_len, MemoryType::HostCached, 16, true);

    vk::BufferImageCopy region{};
    region.bufferOffset = staging.offset;
    region.imageSubresource = vk::ImageSubresourceLayers{
        image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil, 0u, 0u, 1u};
    region.imageExtent = vk::Extent3D{width, height, 1u};
    runtime.DownloadImage(&image, staging.buffer, {&region, 1});

    const std::filesystem::path out_path = UserDir() / "texture_dump" / (stem + ".dds");
    scheduler.DeferPriorityOperation(
        [api, out_path, fmt, width, height, byte_len, staging, &runtime] {
            staging.Invalidate();
            const std::string out_str = out_path.string();
            const bool ok = api->tex_replace_write_dds(out_str.c_str(), static_cast<uint32_t>(fmt),
                                                       width, height, staging.mapped,
                                                       byte_len) != 0;
            runtime.GetStagingPool().FreeDeferred(staging);
            if (ok) {
                std::printf("Texture dump: %s (%ux%u %s, %.1f KiB)\n", out_str.c_str(), width,
                            height, vk::to_string(fmt).c_str(), byte_len / 1024.0);
            } else {
                std::printf("Texture dump: could not write %s\n", out_str.c_str());
            }
        });
}

} // namespace VideoCore::TextureReplace

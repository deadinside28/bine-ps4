// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Dump path for texture replacement: copies level 0 of a guest image into host staging and writes
// a .dds under <user>/texture_dump once the submission completes.
#include "textures/texture_replace.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include <vulkan/vulkan_format_traits.hpp>

#include "bbport_toggles.h"
#include "buffers/buffer.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/image.h"
#include "vulkan/instance.h"
#include "vulkan/staging_pool.h"

namespace VideoCore::TextureReplace {

namespace {

struct DdsMapping {
    vk::Format vk_fmt;
    u32 fourcc;
    u32 dxgi;
    bool uses_dx10;
    u32 block_bytes;
    u32 texel_bytes;
};

[[nodiscard]] DdsMapping LookupDdsMapping(vk::Format fmt) noexcept {
    constexpr std::array<DdsMapping, 17> kMappings = {{
        {vk::Format::eBc1RgbaUnormBlock, 0x31545844u, 0u, false, 8u, 0u},
        {vk::Format::eBc2UnormBlock, 0x33545844u, 0u, false, 16u, 0u},
        {vk::Format::eBc3UnormBlock, 0x35545844u, 0u, false, 16u, 0u},
        {vk::Format::eBc4UnormBlock, 0x31495441u, 0u, false, 8u, 0u},
        {vk::Format::eBc5UnormBlock, 0x32495441u, 0u, false, 16u, 0u},
        {vk::Format::eBc6HUfloatBlock, 0u, 95u, true, 16u, 0u},
        {vk::Format::eBc6HSfloatBlock, 0u, 96u, true, 16u, 0u},
        {vk::Format::eBc7UnormBlock, 0u, 98u, true, 16u, 0u},
        {vk::Format::eBc7SrgbBlock, 0u, 99u, true, 16u, 0u},
        {vk::Format::eBc1RgbaSrgbBlock, 0u, 72u, true, 8u, 0u},
        {vk::Format::eBc2SrgbBlock, 0u, 75u, true, 16u, 0u},
        {vk::Format::eBc3SrgbBlock, 0u, 78u, true, 16u, 0u},
        {vk::Format::eR8G8B8A8Unorm, 0u, 28u, true, 0u, 4u},
        {vk::Format::eR8G8B8A8Srgb, 0u, 29u, true, 0u, 4u},
        {vk::Format::eB8G8R8A8Unorm, 0u, 87u, true, 0u, 4u},
        {vk::Format::eB8G8R8A8Srgb, 0u, 91u, true, 0u, 4u},
        {vk::Format::eR8Unorm, 0u, 61u, true, 0u, 1u},
    }};
    for (const auto& entry : kMappings) {
        if (entry.vk_fmt == fmt) {
            return entry;
        }
    }
    return {};
}

[[nodiscard]] u32 ComputeLevel0ByteSize(vk::Format fmt, u32 width, u32 height) {
    const auto blk_extent = vk::blockExtent(fmt);
    const u32 blk_bytes = vk::blockSize(fmt);
    if (blk_bytes != 0u && (blk_extent[0] != 1u || blk_extent[1] != 1u)) {
        const u32 bx = std::max(1u, (width + blk_extent[0] - 1u) / blk_extent[0]);
        const u32 by = std::max(1u, (height + blk_extent[1] - 1u) / blk_extent[1]);
        return bx * by * blk_bytes;
    }
    return width * height * std::max<u32>(1u, blk_bytes);
}

void StoreLe32(u8* dst, u32 val) noexcept {
    dst[0] = static_cast<u8>(val & 0xFFu);
    dst[1] = static_cast<u8>((val >> 8) & 0xFFu);
    dst[2] = static_cast<u8>((val >> 16) & 0xFFu);
    dst[3] = static_cast<u8>((val >> 24) & 0xFFu);
}

bool WriteDdsFile(const std::filesystem::path& out_path, vk::Format fmt, u32 width, u32 height,
                  const u8* pixels, u32 byte_len) {
    const DdsMapping map = LookupDdsMapping(fmt);
    if (map.block_bytes == 0u && map.texel_bytes == 0u) {
        return false;
    }
    const bool compressed = (map.block_bytes != 0u);
    const u32 pitch_or_linear = compressed ? byte_len : (width * map.texel_bytes);
    const std::size_t hdr_bytes = (compressed && !map.uses_dx10) ? 128u : 148u;
    std::vector<u8> hdr(hdr_bytes, 0u);

    std::memcpy(hdr.data(), "DDS ", 4u);
    StoreLe32(hdr.data() + 4, 124u);
    StoreLe32(hdr.data() + 8, 0x1007u | (compressed ? 0x80000u : 0x8u));
    StoreLe32(hdr.data() + 12, height);
    StoreLe32(hdr.data() + 16, width);
    StoreLe32(hdr.data() + 20, pitch_or_linear);
    StoreLe32(hdr.data() + 28, 1u);
    StoreLe32(hdr.data() + 76, 32u);
    StoreLe32(hdr.data() + 80, 0x4u);
    StoreLe32(hdr.data() + 84, map.uses_dx10 ? 0x30315844u : map.fourcc);
    StoreLe32(hdr.data() + 108, 0x1000u);
    if (map.uses_dx10) {
        StoreLe32(hdr.data() + 128, map.dxgi);
        StoreLe32(hdr.data() + 132, 3u);
        StoreLe32(hdr.data() + 140, 1u);
    }

    std::error_code ec;
    std::filesystem::create_directories(out_path.parent_path(), ec);
    std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    out.write(reinterpret_cast<const char*>(pixels), static_cast<std::streamsize>(byte_len));
    return static_cast<bool>(out);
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
    const std::string stem = key.Stem();
    const vk::Format fmt = image.backing->image.image_ci.format;
    if (!IsDumpable2DColor(image)) {
        std::printf("Texture dump: skipped %s: not a 2D single-layer color image\n", stem.c_str());
        return;
    }
    const DdsMapping map = LookupDdsMapping(fmt);
    if (map.dxgi == 0u && map.fourcc == 0u) {
        std::printf("Texture dump: skipped %s: format %s is not written\n", stem.c_str(),
                    vk::to_string(fmt).c_str());
        return;
    }
    if (!ShouldDump(stem)) {
        return;
    }

    const u32 width = image.info.size.width;
    const u32 height = image.info.size.height;
    const u32 byte_len = ComputeLevel0ByteSize(fmt, width, height);
    const auto staging = runtime.GetStagingPool().Request(byte_len, MemoryType::HostCached, 16, true);

    vk::BufferImageCopy region{};
    region.bufferOffset = staging.offset;
    region.imageSubresource = vk::ImageSubresourceLayers{
        image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil, 0u, 0u, 1u};
    region.imageExtent = vk::Extent3D{width, height, 1u};
    runtime.DownloadImage(&image, staging.buffer, {&region, 1});

    const std::filesystem::path out_path = UserDir() / "texture_dump" / (stem + ".dds");
    scheduler.DeferPriorityOperation([out_path, fmt, width, height, byte_len, staging, &runtime] {
        staging.Invalidate();
        const bool ok = WriteDdsFile(out_path, fmt, width, height, staging.mapped, byte_len);
        runtime.GetStagingPool().FreeDeferred(staging);
        if (ok) {
            std::printf("Texture dump: %s (%ux%u %s, %.1f KiB)\n", out_path.string().c_str(),
                        width, height, vk::to_string(fmt).c_str(), byte_len / 1024.0);
        } else {
            std::printf("Texture dump: could not write %s\n", out_path.string().c_str());
        }
    });
}

} // namespace VideoCore::TextureReplace

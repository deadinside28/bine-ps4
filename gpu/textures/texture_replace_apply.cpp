// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The dump side of texture replacement: a guest image is copied to host memory once per key and
// written as a .dds (one mip level) under <user>/texture_dump. The GPU copy is recorded with the
// guest upload and read after that submission, so the upload path does not wait for it.
#include "textures/texture_replace.h"
#include "bbport_toggles.h"
#include "buffers/buffer.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/image.h"
#include "vulkan/instance.h"
#include "vulkan/staging_pool.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include <vulkan/vulkan_format_traits.hpp>

namespace VideoCore::TextureReplace {

namespace {

struct DdsOut {
    u32 fourcc = 0;
    u32 dxgi = 0;
    bool dx10 = false;
    u32 block_bytes = 0; ///< 0: uncompressed
    u32 texel_bytes = 0;
};

DdsOut OutFormat(vk::Format format) {
    switch (format) {
    case vk::Format::eBc1RgbaUnormBlock: return {0x31545844, 0, false, 8, 0}; // DXT1
    case vk::Format::eBc2UnormBlock: return {0x33545844, 0, false, 16, 0};    // DXT3
    case vk::Format::eBc3UnormBlock: return {0x35545844, 0, false, 16, 0};    // DXT5
    case vk::Format::eBc4UnormBlock: return {0x31495441, 0, false, 8, 0};     // ATI1
    case vk::Format::eBc5UnormBlock: return {0x32495441, 0, false, 16, 0};    // ATI2
    case vk::Format::eBc6HUfloatBlock: return {0, 95, true, 16, 0};
    case vk::Format::eBc6HSfloatBlock: return {0, 96, true, 16, 0};
    case vk::Format::eBc7UnormBlock: return {0, 98, true, 16, 0};
    case vk::Format::eBc7SrgbBlock: return {0, 99, true, 16, 0};
    case vk::Format::eBc1RgbaSrgbBlock: return {0, 72, true, 8, 0};
    case vk::Format::eBc2SrgbBlock: return {0, 75, true, 16, 0};
    case vk::Format::eBc3SrgbBlock: return {0, 78, true, 16, 0};
    case vk::Format::eR8G8B8A8Unorm: return {0, 28, true, 0, 4};
    case vk::Format::eR8G8B8A8Srgb: return {0, 29, true, 0, 4};
    case vk::Format::eB8G8R8A8Unorm: return {0, 87, true, 0, 4};
    case vk::Format::eB8G8R8A8Srgb: return {0, 91, true, 0, 4};
    case vk::Format::eR8Unorm: return {0, 61, true, 0, 1};
    default: return {};
    }
}

u32 CopyBytes(vk::Format format, u32 width, u32 height) {
    const auto block = vk::blockExtent(format);
    const u32 block_bytes = vk::blockSize(format);
    if (block_bytes != 0 && (block[0] != 1 || block[1] != 1)) {
        return std::max(1u, (width + block[0] - 1) / block[0]) *
               std::max(1u, (height + block[1] - 1) / block[1]) * block_bytes;
    }
    return width * height * std::max<u32>(1u, vk::blockSize(format));
}

void PutLe32(std::vector<u8>& out, size_t at, u32 value) {
    out[at + 0] = u8(value);
    out[at + 1] = u8(value >> 8);
    out[at + 2] = u8(value >> 16);
    out[at + 3] = u8(value >> 24);
}

bool WriteDds(const std::filesystem::path& path, vk::Format format, u32 width, u32 height,
              const u8* data, u32 bytes) {
    const DdsOut out = OutFormat(format);
    if (out.block_bytes == 0 && out.texel_bytes == 0) {
        return false;
    }
    const bool compressed = out.block_bytes != 0;
    const u32 pitch = compressed ? bytes : width * out.texel_bytes;
    std::vector<u8> header(compressed && !out.dx10 ? 128 : 148, 0);
    std::memcpy(header.data(), "DDS ", 4);
    PutLe32(header, 4, 124);
    PutLe32(header, 8, 0x1 | 0x2 | 0x4 | 0x1000 | (compressed ? 0x80000u : 0x8u));
    PutLe32(header, 12, height);
    PutLe32(header, 16, width);
    PutLe32(header, 20, pitch);
    PutLe32(header, 28, 1);
    PutLe32(header, 76, 32); // ddspf.dwSize
    if (out.dx10) {
        PutLe32(header, 80, 0x4); // DDPF_FOURCC
        PutLe32(header, 84, 0x30315844); // "DX10"
    } else {
        PutLe32(header, 80, 0x4);
        PutLe32(header, 84, out.fourcc);
    }
    PutLe32(header, 108, 0x1000); // DDSCAPS_TEXTURE
    if (out.dx10) {
        PutLe32(header, 128, out.dxgi);
        PutLe32(header, 132, 3); // D3D10_RESOURCE_DIMENSION_TEXTURE2D
        PutLe32(header, 136, 0);
        PutLe32(header, 140, 1);
        PutLe32(header, 144, 0);
    }
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    if (!file) {
        return false;
    }
    file.write(reinterpret_cast<const char*>(header.data()), std::streamsize(header.size()));
    file.write(reinterpret_cast<const char*>(data), bytes);
    return bool(file);
}

} // namespace

void ScheduleDump(Image& image, const Key& key, Vulkan::Runtime& runtime,
                  Vulkan::Scheduler& scheduler) {
    if (!DumpEnabled()) {
        return;
    }
    const ImageInfo& info = image.info;
    const std::string stem = key.Stem();
    const vk::Format format = image.backing->image.image_ci.format;
    if (info.guest_address == 0 || info.size.depth != 1 || info.resources.layers != 1 ||
        info.num_samples != 1 || info.props.is_depth || info.props.is_volume ||
        info.size.width == 0 || info.size.height == 0 || image.backing->state.layout ==
                                                               vk::ImageLayout::eUndefined) {
        std::printf("Texture dump: skipped %s: not a 2D single-layer color image\n", stem.c_str());
        return;
    }
    if (OutFormat(format).dxgi == 0 && OutFormat(format).fourcc == 0) {
        std::printf("Texture dump: skipped %s: format %s is not written\n", stem.c_str(),
                    vk::to_string(format).c_str());
        return;
    }
    // Only now is the key worth remembering: a shape that is skipped above may still arrive as a
    // dumpable image later in the session.
    if (!ShouldDump(stem)) {
        return;
    }
    const u32 bytes = CopyBytes(format, info.size.width, info.size.height);
    const auto staging = runtime.GetStagingPool().Request(bytes, MemoryType::HostCached, 16, true);
    const vk::BufferImageCopy copy{
        .bufferOffset = staging.offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource{
            .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset = {0, 0, 0},
        .imageExtent = {info.size.width, info.size.height, 1},
    };
    runtime.DownloadImage(&image, staging.buffer, {&copy, 1});
    const std::filesystem::path path = UserDir() / "texture_dump" / (stem + ".dds");
    const u32 width = info.size.width, height = info.size.height;
    scheduler.DeferPriorityOperation([path, format, width, height, bytes, staging, &runtime] {
        staging.Invalidate();
        const bool written = WriteDds(path, format, width, height, staging.mapped, bytes);
        runtime.GetStagingPool().FreeDeferred(staging);
        if (written) {
            BbStats::tex_dump_files.fetch_add(1, std::memory_order_relaxed);
            std::printf("Texture dump: %s (%ux%u %s, %.1f KiB)\n", path.string().c_str(), width,
                        height, vk::to_string(format).c_str(), bytes / 1024.0);
        } else {
            std::printf("Texture dump: could not write %s\n", path.string().c_str());
        }
    });
}

} // namespace VideoCore::TextureReplace

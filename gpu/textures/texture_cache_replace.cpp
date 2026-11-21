// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The texture cache's side of texture replacement: after a guest image is uploaded whole, its
// level 0 is hashed, the guest copy is dumped once (BB_TEX_DUMP) and a mod's host image of the
// same key is sampled in its place. The guest's memory and image are left alone; only GetImage,
// views and barriers switch to the replacement (textures/image.cpp).
#include "textures/texture_cache.h"
#include "bbport_toggles.h"
#include "buffers/buffer.h"
#include "common/assert.h"
#include "render/bindless.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/texture_replace.h"
#include "vulkan/instance.h"
#include "vulkan/staging_pool.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>

namespace VideoCore {

namespace {

vk::FormatFeatureFlags2 ReplacementFeatures() {
    return vk::FormatFeatureFlagBits2::eSampledImage | vk::FormatFeatureFlagBits2::eTransferSrc |
           vk::FormatFeatureFlagBits2::eTransferDst;
}

/// Why this guest image cannot sample a host replacement ("": it can).
const char* ReplacementRejection(const Image& image) {
    const ImageInfo& info = image.info;
    if (info.skip_levels != 0) {
        return "the texture-quality levels of the image are reduced";
    }
    if (info.props.is_depth || info.props.is_volume) {
        return "a depth or volume image";
    }
    if (info.type != Gcn::ImageType::Color2D || info.resources.layers != 1 ||
        info.size.depth != 1) {
        return "not a 2D single-layer image";
    }
    if (info.num_samples != 1) {
        return "a multisampled image";
    }
    if (image.Content().usage.render_target || image.Content().usage.depth_target || image.Content().usage.storage) {
        return "bound as a target or storage image";
    }
    return "";
}

} // namespace

void TextureCache::MaybeTextureReplacement(Image& image) {
    if (!TextureReplace::Enabled() || image.suppress_replacement) {
        return;
    }
    const ImageInfo& info = image.info;
    if (info.pixel_format == vk::Format::eUndefined || info.guest_address == 0 ||
        info.mips_layout[0].size == 0) {
        return;
    }
    const ImageInfo& guest = image.guest_info;
    const auto* bytes = std::bit_cast<const u8*>(guest.guest_address);
    const TextureReplace::Key key = TextureReplace::MakeKey(guest, bytes);
    if (TextureReplace::DumpEnabled() && info.skip_levels == 0) {
        TextureReplace::ScheduleDump(image, key, runtime, scheduler);
    }
    ApplyTextureReplacement(image, key);
}

void TextureCache::ApplyTextureReplacement(Image& image, const TextureReplace::Key& key) {
    if (image.HasReplacement() && image.replacement->key == key) {
        return; // already this file (a refresh of its guest copy, or a second upload)
    }
    if (const char* why = ReplacementRejection(image); *why) {
        TextureReplace::NoteRejected(key, why);
        return;
    }
    // Before the load: a file edited while it is read leaves the old generation here, and the
    // next bind reloads (the safe direction).
    const u64 generation = TextureReplace::Generation();
    const std::shared_ptr<const TextureReplace::ReplacedTexture> texture =
        TextureReplace::Lookup(key);
    if (!texture) {
        return;
    }
    if (image.HasReplacement()) {
        TextureReplace::NoteRejected(
            key, "the image already samples another replacement (restart to change its shape)");
        return;
    }
    if (texture->width == 0 || texture->height == 0 || texture->levels == 0 ||
        texture->mips.size() != texture->levels) {
        TextureReplace::NoteRejected(key, "the replacement has no levels");
        return;
    }
    const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eSampled |
                                      vk::ImageUsageFlagBits::eTransferSrc |
                                      vk::ImageUsageFlagBits::eTransferDst;
    if (!instance.IsFormatSupported(texture->format, ReplacementFeatures())) {
        TextureReplace::NoteRejected(key, "the replacement format is not supported for sampling");
        return;
    }
    const auto properties = instance.GetImageFormatProperties(
        texture->format, vk::ImageType::e2D, vk::ImageTiling::eOptimal, usage, {});
    if (properties.result != vk::Result::eSuccess ||
        texture->width > properties.value.imageFormatProperties.maxExtent.width ||
        texture->height > properties.value.imageFormatProperties.maxExtent.height) {
        TextureReplace::NoteRejected(key, "the replacement size or format is not usable here");
        return;
    }

    auto replacement = std::make_unique<Image::Replacement>();
    replacement->format = texture->format;
    replacement->size = {texture->width, texture->height, 1};
    replacement->levels = texture->levels;
    replacement->format_features = ReplacementFeatures();
    replacement->usage_flags = usage;
    replacement->key = key;
    replacement->texture = texture;
    replacement->generation = generation;
    replacement->image = HostImage{instance.GetDevice(), instance.GetAllocator()};
    replacement->image.Create(vk::ImageCreateInfo{
        .imageType = vk::ImageType::e2D,
        .format = texture->format,
        .extent{texture->width, texture->height, 1},
        .mipLevels = texture->levels,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = usage,
        .initialLayout = vk::ImageLayout::eUndefined,
    });
    replacement->bytes = replacement->image.size_bytes;
    Vulkan::SetObjectName(instance.GetDevice(), replacement->image.image,
                          "texture replacement {}x{} {} L{} {} for {:#x} {}x{}", texture->width,
                          texture->height, vk::to_string(texture->format).c_str(),
                          texture->levels, texture->path.c_str(),
                          image.info.guest_address, image.info.size.width,
                          image.info.size.height);
    BbStats::tex_replace_bytes.fetch_add(replacement->bytes, std::memory_order_relaxed);
    BbStats::tex_replace_images.fetch_add(1, std::memory_order_relaxed);
    // The host image is new: its own layout state starts at undefined (the guest image's state
    // stays in `backing` for the day the replacement has to be given up).
    image.replacement = std::move(replacement);
    UploadReplacementLevels(image, *texture);
    image.Content().flags &= ~ImageFlagBits::Dirty;
    image.Content().resident_level = 0;
    BumpImageStateEpoch();
    NoteImagesChanged(image);
    std::printf("Texture replace: %s for guest %#lx %ux%u %s: %s %ux%u, %u level%s (%.1f MiB)\n",
                key.Stem().c_str(), static_cast<unsigned long>(image.info.guest_address),
                image.info.size.width,
                image.info.size.height, vk::to_string(image.info.pixel_format).c_str(),
                texture->path.c_str(), texture->width, texture->height, texture->levels,
                texture->levels == 1 ? "" : "s", texture->bytes / 1048576.0);
}

void TextureCache::UploadReplacementLevels(Image& image,
                                           const TextureReplace::ReplacedTexture& texture) {
    ASSERT(image.HasReplacement());
    u64 total = 0;
    for (const auto& level : texture.mips) {
        total += (level.size() + 255) & ~u64(255);
    }
    if (total == 0) {
        return;
    }
    const auto staging =
        runtime.GetStagingPool().Request(total, MemoryType::HostCached, 256, false);
    u64 offset = 0;
    boost::container::small_vector<vk::BufferImageCopy, 16> copies;
    for (u32 level = 0; level < texture.mips.size(); ++level) {
        const auto& data = texture.mips[level];
        std::memcpy(staging.mapped + offset, data.data(), data.size());
        copies.push_back({
            .bufferOffset = staging.offset + offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource{vk::ImageAspectFlagBits::eColor, level, 0, 1},
            .imageOffset = {0, 0, 0},
            .imageExtent{std::max(1u, texture.width >> level),
                         std::max(1u, texture.height >> level), 1},
        });
        offset += (data.size() + 255) & ~u64(255);
    }
    staging.Flush();
    runtime.UploadImage(&image, staging.buffer, copies, texture.format);
}

void TextureCache::ReloadTextureReplacement(Image& image) {
    if (!image.HasReplacement()) {
        return;
    }
    auto& replacement = *image.replacement;
    // Read before the load: a change during it leaves the old generation, and the next bind tries
    // again rather than missing the new file.
    const u64 generation = TextureReplace::Generation();
    const auto texture = TextureReplace::Lookup(replacement.key);
    if (!texture) {
        replacement.generation = generation;
        std::printf("Texture replace: %s was removed; its last host image stays until restart\n",
                    replacement.key.Stem().c_str());
        return;
    }
    if (texture == replacement.texture) {
        // Another key's file changed: this image's data is the same.
        replacement.generation = generation;
        return;
    }
    if (texture->format != replacement.format || texture->width != replacement.size.width ||
        texture->height != replacement.size.height ||
        texture->levels != replacement.levels) {
        replacement.generation = generation;
        std::printf("Texture replace: %s changed size/format/mips (now %ux%u %s L%u); restart to "
                    "apply it\n",
                    replacement.key.Stem().c_str(), texture->width, texture->height,
                    vk::to_string(texture->format).c_str(), texture->levels);
        return;
    }
    UploadReplacementLevels(image, *texture);
    replacement.texture = texture;
    replacement.generation = generation;
    NoteImagesChanged(image);
    std::printf("Texture replace: reloaded %s from %s (%ux%u, %u level%s)\n",
                replacement.key.Stem().c_str(), texture->path.c_str(), texture->width,
                texture->height, texture->levels, texture->levels == 1 ? "" : "s");
}

void TextureCache::DropTextureReplacement(Image& image, const char* why) {
    if (!image.HasReplacement()) {
        return;
    }
    std::unique_ptr<Image::Replacement> dead = std::move(image.replacement);
    BbStats::tex_replace_bytes.fetch_sub(dead->bytes, std::memory_order_relaxed);
    BbStats::tex_replace_images.fetch_sub(1, std::memory_order_relaxed);
    const std::string stem = dead->key.Stem();
    // Commands already recorded may name this image and its views: they go with the GPU's
    // current tick, as a deleted image's do.
    scheduler.DeferOperation([this, dead = std::move(dead)]() mutable {
        // BB_BINDLESS_READY_TICK: see TextureCache::DeleteImage: retire at this recording's tick.
        if (Vulkan::Bindless::ReadyTickWanted()) {
            Vulkan::Bindless::NotifyTick(scheduler.CurrentTick());
        }
        for (const ImageViewId view_id : dead->view_ids) {
            // BB_V2_BINDLESS: the replacement's views are about to be destroyed.
            Vulkan::Bindless::ReleaseView(u64(view_id.index) + 1);
            slot_image_views.erase(view_id);
        }
    });
    // The guest's memory was never touched; its host copy may have missed writes while the mod
    // was sampled, so it is uploaded again before the image is used as a view or a copy source.
    image.Content().flags |= ImageFlagBits::CpuDirty;
    NoteImagesChanged(image);
    std::printf("Texture replace: %s dropped (%s); the guest texture is used again\n", stem.c_str(),
                why);
}

} // namespace VideoCore

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The texture cache: construction, lookup, overlap resolution, bindings and samplers.
#include "textures/texture_cache.h"
#include "render/pass_deps.h"
#include "render/pass_journal.h"
#include "render/target_view_directory.h"
#include "render/worker_command_stream.h"
#include "gnm_lib/bbport_gnm_census.h"
#include "shim/bb_env.h"
#include "textures/image_spares.h"

#include <xxhash.h>

#include "common/assert.h"
#include "common/hash.h"
#include "core/emulator_settings.h"
#include "textures/format_class.h"
#include "buffers/buffer_cache.h"
#include "bbport_settings.h"
#include "vulkan/instance.h"
#include "render/runtime.h"
#include "render/scheduler.h"

namespace VideoCore {

namespace {

/// Submissions an image must have been unused before an overlap may evict it.
constexpr u64 TicksBeforeRemoval = 32;

/// The slot of a FindImage result.
u64 FoundSlot(const ImageInfo& bine_info, TextureCache::BindingType bine_type, bool bine_exactFmt) {
    u64 bine_key = bine_info.guest_address ^ u64(bine_info.guest_size) << 17 ^ u64(bine_info.pixel_format) << 40 ^
              u64(bine_info.size.width) << 24 ^ bine_info.size.height ^ u64(bine_type) << 58 ^ u64(bine_exactFmt) << 63;
    bine_key = (bine_key ^ bine_key >> 33) * 0xFF51AFD7ED558CCDull;
    bine_key = (bine_key ^ bine_key >> 33) * 0xC4CEB9FE1A85EC53ull;
    return bine_key ^ bine_key >> 33;
}

} // namespace

TextureCache::TextureCache(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                           Vulkan::Runtime& bine_runtime, BbCp::CommandProcessor* bine_commandProcessor,
                           BufferCache& bine_bufferCache, BbMem::PageWatch& bine_pageWatch)
    : instance{bine_instance}, scheduler{bine_scheduler}, runtime{bine_runtime},
      command_processor{bine_commandProcessor}, buffer_cache{bine_bufferCache},
      page_watch{bine_pageWatch}, detiler{instance, scheduler, runtime, buffer_cache.GetStreamBuffer()},
      readback_linear_images{EmulatorSettings.IsReadbackLinearImagesEnabled()} {
    const u32 bine_maxSamplers = instance.GetMaxSamplerAllocationCount();
    trigger_gc_samplers = bine_maxSamplers * 3 / 4;
    pressure_gc_samplers = bine_maxSamplers * 7 / 8;
    critical_gc_samplers = bine_maxSamplers * 15 / 16;
    if (!bb_env_off("BB_V2_CUBE_DUMMY") && instance.GetDevice()) {
        // The shader addresses the six cube faces through a 2D array descriptor.
        cube_dummy_image = HostImage{instance.GetDevice(), instance.GetAllocator()};
        cube_dummy_image.Create({
            .flags = vk::ImageCreateFlagBits::eCubeCompatible,
            .imageType = vk::ImageType::e2D,
            .format = vk::Format::eR8G8B8A8Unorm,
            .extent = {1, 1, 1},
            .mipLevels = 1, .arrayLayers = 6, .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
        });
        const vk::ImageSubresourceRange range{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 6};
        const vk::Image image = cube_dummy_image;
        cube_dummy_view = instance.GetDevice().createImageViewUnique({
            .image = image, .viewType = vk::ImageViewType::e2DArray,
            .format = vk::Format::eR8G8B8A8Unorm, .subresourceRange = range,
        }).value;
        scheduler.RecordInternal("initialize cube dummy", 24, [image, range](vk::CommandBuffer cb) {
            vk::ImageMemoryBarrier2 barrier{
                .dstStageMask = vk::PipelineStageFlagBits2::eClear,
                .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image, .subresourceRange = range,
            };
            const vk::DependencyInfo dep{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
            cb.pipelineBarrier2(dep);
            cb.clearColorImage(image, barrier.newLayout, vk::ClearColorValue{}, range);
            barrier.srcStageMask = barrier.dstStageMask;
            barrier.srcAccessMask = barrier.dstAccessMask;
            barrier.dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics;
            barrier.dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead;
            barrier.oldLayout = barrier.newLayout;
            barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
            cb.pipelineBarrier2(dep);
        });
    }
    UpdateMemoryBudget();
    ImageSpares::Start(instance.GetDevice(), instance.GetAllocator(), instance.GetTotalMemoryBudget());
}

TextureCache::~TextureCache() {
    Vulkan::Wave5::GlobalTargetViewDirectory().Clear();
    Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().Clear();
    image_defined_states_.clear();
    ImageSpares::Stop();
    HostImage::TrimRecycled(0);
}

bool TextureCache::HasDefinedContents(ImageId bine_imageId) const noexcept {
    if (!slot_images.is_allocated(bine_imageId)) {
        return true;
    }
    const Image& bine_image = slot_images[bine_imageId];
    return Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().HasImageDefinedContents(
        bine_image.image_uid);
}

void TextureCache::SetDefinedContents(ImageId bine_imageId, bool bine_hasDefined) noexcept {
    if (!slot_images.is_allocated(bine_imageId)) {
        return;
    }
    const Image& bine_image = slot_images[bine_imageId];
    if (bine_imageId.index >= image_defined_states_.size()) {
        image_defined_states_.resize(static_cast<std::size_t>(bine_imageId.index) + 64u);
    }
    image_defined_states_[bine_imageId.index] = ImageDefinedState{
        .image_uid = bine_image.image_uid,
        .has_defined_contents = bine_hasDefined,
    };
    Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().SetImageDefinedContents(
        bine_image.image_uid, bine_image.info.guest_address, bine_image.info.guest_size,
        bine_hasDefined);
}

void TextureCache::InvalidateDefinedContentsRange(VAddr bine_addr, size_t bine_size) {
    if (bine_addr == 0 || bine_size == 0) {
        return;
    }
    const VAddr bine_rangeEnd =
        (bine_size > ~VAddr{0} - bine_addr) ? ~VAddr{0} : (bine_addr + bine_size);
    std::scoped_lock bine_lk{mutex};
    ForEachImageInRegion(bine_addr, bine_size, [&](ImageId bine_id, Image& bine_img) {
        const VAddr bine_start = bine_img.info.guest_address;
        const VAddr bine_end = bine_start + bine_img.info.guest_size;
        if (bine_addr <= bine_start && bine_end <= bine_rangeEnd) {
            SetDefinedContents(bine_id, false);
        }
    });
    Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().InvalidateFullRange(bine_addr,
                                                                                bine_size);
}

void TextureCache::PublishTargetViewForImage(const Image& bine_image, const ImageDesc& bine_desc,
                                             const ImageView& bine_view,
                                             bool bine_isDepth) noexcept {
    if (!Vulkan::Wave5::TargetViewDirEnabled() || bine_image.HasReplacement() ||
        bine_image.scene_proxy || !bine_image.backing || !bine_view.image_view) {
        return;
    }
    const u64 bine_addr = bine_desc.info.guest_address != 0 ? bine_desc.info.guest_address
                                                            : bine_image.info.guest_address;
    if (bine_addr == 0) {
        return;
    }
    const u64 bine_size = bine_desc.info.guest_size != 0
                              ? static_cast<u64>(bine_desc.info.guest_size)
                              : static_cast<u64>(bine_image.info.guest_size);
    const u32 bine_mip = bine_view.info.range.base.level;
    const u32 bine_width = std::max(bine_image.info.size.width >> bine_mip, 1u);
    const u32 bine_height = std::max(bine_image.info.size.height >> bine_mip, 1u);
    Vulkan::Wave5::GlobalTargetViewDirectory().Publish(Vulkan::Wave5::TargetViewEntry{
        .guest_addr = bine_addr,
        .guest_size = bine_size,
        .image = bine_image.GetImage(),
        .image_view = *bine_view.image_view,
        .format = bine_view.info.format,
        .width = bine_width,
        .height = bine_height,
        .num_samples = bine_image.backing->num_samples,
        .base_mip_level = bine_mip,
        .base_array_layer = bine_view.info.range.base.layer,
        .layer_count = std::max(bine_view.info.range.extent.layers, 1u),
        .is_depth = bine_isDepth,
        .has_stencil = bine_isDepth && bool(bine_image.info.props.has_stencil),
        .generation = 0,
    });
}

void TextureCache::InvalidateTargetViewForImage(const Image& bine_image) noexcept {
    Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().EvictImage(bine_image.image_uid);
    const u64 bine_begin = bine_image.info.guest_address;
    if (bine_begin == 0) {
        return;
    }
    const u64 bine_size = std::max<u64>(bine_image.info.guest_size, 1u);
    const u64 bine_end =
        (bine_size > ~u64{0} - bine_begin) ? ~u64{0} : (bine_begin + bine_size);
    Vulkan::Wave5::GlobalTargetViewDirectory().InvalidateRange(bine_begin, bine_end);
}

u64 TextureCache::CurrentTick() const {
    return scheduler.CurrentTick();
}

std::string TextureCache::DescribeImagesIn(VAddr bine_addr, u64 bine_size) {
    std::unique_lock bine_lock{mutex, std::try_to_lock}; // the caller may hold it already
    if (!bine_lock.owns_lock()) {
        return " [images: not looked up]";
    }
    std::string bine_out;
    int bine_count = 0;
    ForEachImageInRegion(bine_addr, bine_size, [&](ImageId, Image& bine_image) {
        if (bine_count++ < 3) {
            bine_out += fmt::format(" [image {:#x}+{:#x} {}x{} fmt {} tile {}{}{}]",
                               bine_image.info.guest_address, bine_image.info.guest_size,
                               bine_image.info.size.width, bine_image.info.size.height,
                               u32(bine_image.info.pixel_format), u32(bine_image.info.tile_mode),
                               bine_image.Content().usage.render_target ? " RT" : "",
                               True(bine_image.Content().flags & ImageFlagBits::GpuModified) ? " gpu" : "");
        }
    });
    if (bine_count > 3) {
        bine_out += fmt::format(" +{} more", bine_count - 3);
    }
    return bine_out;
}


u32 TextureCache::SkipLevelsFor(const ImageDesc& bine_desc) {
    static const int bine_forced = [] {
        const char* bine_env = bb_env("BB_TEXTURE_QUALITY");
        if (!bine_env || !*bine_env) {
            return -1;
        }
        for (int bine_q = 0; bine_q < BbSettings::TqCount; ++bine_q) {
            if (std::strcmp(bine_env, BbSettings::TextureQualityName(bine_q)) == 0) {
                return bine_q;
            }
        }
        return -1;
    }();
    int bine_quality = bine_forced >= 0 ? bine_forced : BbSettings::Get().texture_quality.load(std::memory_order_relaxed);
    if (bine_quality == BbSettings::TqAuto) {
        bine_quality = instance.GetTotalMemoryBudget() <= (u64{3} << 30) ? BbSettings::TqHalf
                                                                     : BbSettings::TqFull;
    }
    const u32 bine_wanted = bine_quality == BbSettings::TqQuarter ? 2 : bine_quality == BbSettings::TqHalf ? 1 : 0;
    const ImageInfo& bine_info = bine_desc.info;
    // Sampled, block-compressed, mipmapped 2D textures the CPU wrote (the materials): not render
    // targets, storage, depth or lookup tables (whose texel sizes shaders may rely on).
    if (bine_wanted == 0 || bine_desc.type != BindingType::Texture || bine_desc.view_info.is_storage ||
        !bine_info.props.is_block || bine_info.props.is_depth || bine_info.props.is_volume ||
        bine_info.num_samples != 1 || bine_info.resources.levels < 3 ||
        whole_textures.contains(bine_info.guest_address)) {
        return 0;
    }
    u32 bine_skip = 0;
    while (bine_skip < bine_wanted && bine_info.resources.levels - bine_skip >= 3 &&
           std::min(bine_info.size.width, bine_info.size.height) >> bine_skip >= 512) {
        ++bine_skip;
    }
    if (bine_skip != 0 && buffer_cache.IsRegionGpuModified(bine_info.guest_address, bine_info.guest_size)) {
        return 0; // the GPU wrote it: a render to texture
    }
    return bine_skip;
}

void TextureCache::AdjustView(const Image& bine_image, ImageViewInfo& bine_view) {
    const u32 bine_skip = bine_image.info.skip_levels;
    if (bine_skip == 0) {
        return;
    }
    // Guest levels [first, last] -> the image's: those it left out become its level 0.
    const u32 bine_first = bine_view.range.base.level;
    const u32 bine_last = bine_first + std::max(bine_view.range.extent.levels, 1u) - 1;
    const u32 bine_levels = bine_image.info.resources.levels;
    const u32 bine_newFirst = std::min(bine_first > bine_skip ? bine_first - bine_skip : 0u, bine_levels - 1);
    const u32 bine_newLast = std::min(bine_last > bine_skip ? bine_last - bine_skip : 0u, bine_levels - 1);
    bine_view.range.base.level = bine_newFirst;
    bine_view.range.extent.levels = std::max(bine_newLast, bine_newFirst) - bine_newFirst + 1;
    bine_view.min_lod = bine_view.min_lod > bine_skip * 256 ? bine_view.min_lod - bine_skip * 256 : 0;
}
ImageId TextureCache::InsertImage(const ImageInfo& bine_info) {
    if (bine_info.guest_address != 0) {
        const u64 bine_begin = bine_info.guest_address;
        const u64 bine_size = std::max<u64>(bine_info.guest_size, 1u);
        const u64 bine_end =
            (bine_size > ~u64{0} - bine_begin) ? ~u64{0} : (bine_begin + bine_size);
        Vulkan::Wave5::GlobalTargetViewDirectory().InvalidateRange(bine_begin, bine_end);
    }
    const ImageId bine_id = slot_images.insert(instance, runtime, slot_image_views, bine_info);
    RegisterImage(bine_id);
    SetDefinedContents(bine_id, false);
    return bine_id;
}

ImageId TextureCache::FindImage(ImageDesc& bine_desc, bool bine_exactFmt) {
    // BB_EXP_PASS_DEPS: an earlier pass drawing into these bytes is recorded first (before the lock).
    if (Image::binding_lane != 0 && Vulkan::PassDeps::Enabled()) {
        Vulkan::PassDeps::WaitForWriters(bine_desc.info.guest_address,
                                         std::max<u64>(bine_desc.info.guest_size, 1));
    }
    // Pass workers (binding_lane != 0) find and create images at once: the whole entry point
    // holds the cache lock (one lock: two locks taken in either order deadlocked).
    std::unique_lock draw_lock{mutex, std::defer_lock};
    if (Image::binding_lane != 0) {
        draw_lock.lock();
    }
    const Vulkan::PassDeps::NoWait no_deps_inside; // a nested lookup holds the cache lock
    const ImageInfo& bine_info = bine_desc.info;
    ASSERT(bine_info.guest_address != 0);
    std::scoped_lock bine_lock{mutex};

    // A remembered result: an exact match stays valid while that image is registered with the
    // same description, a resolved overlap (a view into another image) until any registration
    // changes.
    FoundImage& bine_found = found_images[FoundSlot(bine_info, bine_desc.type, bine_exactFmt) % found_images.size()];
    const auto bine_stillExact = [&] {
        if (bine_found.view_mip >= 0 || bine_found.view_slice >= 0 || !bine_found.image_id) {
            return false;
        }
        const Image& bine_image = slot_images[bine_found.image_id];
        return True(bine_image.cache_flags & ImageFlagBits::Registered) &&
               bine_image.guest_info.guest_address == bine_info.guest_address &&
               bine_image.guest_info.guest_size == bine_info.guest_size && bine_image.guest_info.size == bine_info.size &&
               bine_image.guest_info.pixel_format == bine_info.pixel_format;
    };
    if ((bine_found.generation == RangeGeneration(bine_info.guest_address, bine_info.guest_size) ||
         bine_stillExact()) &&
        bine_found.address == bine_info.guest_address && bine_found.size == bine_info.guest_size &&
        bine_found.extent == bine_info.size && bine_found.format == bine_info.pixel_format &&
        bine_found.type == bine_info.type && bine_found.exact_fmt == bine_exactFmt && bine_found.binding == bine_desc.type &&
        bine_found.levels == bine_info.resources.levels && bine_found.layers == bine_info.resources.layers &&
        !BbToggle::Disabled(BbToggle::FindImageCache)) {
        Image& bine_image = slot_images[bine_found.image_id];
        bine_image.tick_accessed_last = CurrentTick();
        TouchImage(bine_image);
        if (bine_found.view_mip > 0) {
            bine_desc.view_info.range.base.level = bine_found.view_mip;
        }
        if (bine_found.view_slice > 0) {
            bine_desc.view_info.range.base.layer = bine_found.view_slice;
        }
        AdjustView(bine_image, bine_desc.view_info);
        return bine_found.image_id;
    }

    ImageIds bine_overlapping;
    ForEachImageInRegion(bine_info.guest_address, bine_info.guest_size,
                         [&](ImageId bine_id, Image&) { bine_overlapping.push_back(bine_id); });
    // A texture without its largest levels (texture_quality) serves only the sampled binding of
    // that very texture: bound otherwise, or met by another image over it, it goes (made again
    // whole) and its address keeps its textures whole from then on.
    for (auto bine_it = bine_overlapping.begin(); bine_it != bine_overlapping.end();) {
        const Image& bine_cached = slot_images[*bine_it];
        if (bine_cached.info.skip_levels == 0) {
            ++bine_it;
            continue;
        }
        const ImageInfo& bine_whole = bine_cached.guest_info;
        const bool bine_same = bine_desc.type == BindingType::Texture &&
                          bine_whole.guest_address == bine_info.guest_address &&
                          bine_whole.guest_size == bine_info.guest_size && bine_whole.size == bine_info.size &&
                          bine_whole.type == bine_info.type && bine_whole.resources == bine_info.resources &&
                          IsVulkanFormatCompatible(bine_whole.pixel_format, bine_info.pixel_format);
        if (bine_same) {
            ++bine_it;
            continue;
        }
        whole_textures.insert(bine_whole.guest_address);
        const ImageId bine_id = *bine_it;
        bine_it = bine_overlapping.erase(bine_it);
        FreeImage(bine_id);
    }

    // An exact match: same place, size and extent, a compatible format and the type (but for
    // 1x1x1 images); the last one wins.
    ImageId bine_imageId{};
    for (const ImageId bine_id : bine_overlapping) {
        const ImageInfo& bine_cached = slot_images[bine_id].guest_info;
        if (bine_cached.guest_address == bine_info.guest_address && bine_cached.guest_size == bine_info.guest_size &&
            bine_cached.size == bine_info.size &&
            IsVulkanFormatCompatible(bine_cached.pixel_format, bine_info.pixel_format) &&
            (bine_cached.type == bine_info.type || bine_info.size == Extent3D{1, 1, 1}) &&
            (!bine_exactFmt || bine_cached.pixel_format == bine_info.pixel_format)) {
            bine_imageId = bine_id;
        }
    }

    // Else resolve the overlaps one by one, carrying the merged result.
    int bine_viewMip = -1;
    int bine_viewSlice = -1;
    if (!bine_imageId) {
        for (const ImageId bine_id : bine_overlapping) {
            bine_viewMip = -1;
            bine_viewSlice = -1;
            const ImageInfo& bine_merged = bine_imageId ? slot_images[bine_imageId].info : bine_info;
            const auto [resolved, mip, slice] = ResolveOverlap(bine_merged, bine_desc.type, bine_id, bine_imageId);
            if (resolved) {
                bine_imageId = resolved;
                bine_viewMip = mip;
                bine_viewSlice = slice;
            }
        }
    }
    if (bine_imageId) {
        const Image& bine_resolved = slot_images[bine_imageId];
        if (bine_exactFmt && bine_info.pixel_format != bine_resolved.guest_info.pixel_format) {
            bine_imageId = {}; // the very format is needed
        } else if (bine_resolved.guest_info.resources < bine_info.resources) {
            FreeImage(bine_imageId); // picked up wrongly
            bine_imageId = {};
            LOG_WARNING(Render_Vulkan, "Image overlap resolve failed");
        }
    }
    if (!bine_imageId) {
        if (const u32 bine_skip = SkipLevelsFor(bine_desc)) {
            bine_imageId = InsertImage(bine_info.Reduced(bine_skip));
            slot_images[bine_imageId].guest_info = bine_info;
        } else {
            bine_imageId = InsertImage(bine_info);
        }
    }

    Image& bine_image = slot_images[bine_imageId];
    bine_image.tick_accessed_last = CurrentTick();
    TouchImage(bine_image);
    // A subresource of a larger image: where the view starts.
    if (bine_viewMip > 0) {
        bine_desc.view_info.range.base.level = bine_viewMip;
    }
    if (bine_viewSlice > 0) {
        bine_desc.view_info.range.base.layer = bine_viewSlice;
    }
    AdjustView(bine_image, bine_desc.view_info);
    bine_found = FoundImage{
        .address = bine_info.guest_address,
        .size = bine_info.guest_size,
        .extent = bine_info.size,
        .format = bine_info.pixel_format,
        .type = bine_info.type,
        .exact_fmt = bine_exactFmt,
        .binding = bine_desc.type,
        .levels = bine_info.resources.levels,
        .layers = bine_info.resources.layers,
        .generation = RangeGeneration(bine_info.guest_address, bine_info.guest_size),
        .image_id = bine_imageId,
        .view_mip = bine_viewMip,
        .view_slice = bine_viewSlice,
    };
    return bine_imageId;
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& bine_requested, BindingType bine_binding,
                                          ImageId bine_cacheId) {
    Image& bine_cached = slot_images[bine_cacheId];
    if (!bine_cached.info.props.is_depth && !bine_requested.props.is_depth) {
        return {};
    }
    // Recreated with the other aspect or more subresources; else the view handles it.
    bool bine_recreate = bine_cached.info.resources < bine_requested.resources;
    switch (bine_binding) {
    case BindingType::Texture:
        // A depth texture where the cache holds a color image of the same bits.
        bine_recreate |= bine_requested.props.is_depth && !bine_cached.info.props.is_depth;
        break;
    case BindingType::Storage:
        bine_recreate |= bine_cached.info.props.is_depth;
        break;
    case BindingType::RenderTarget:
        ASSERT(!bine_requested.props.is_depth);
        bine_recreate |= bine_cached.info.props.is_depth;
        break;
    case BindingType::DepthTarget:
        // A color image becomes a depth image; a depth image needs the same aspects and bits.
        bine_recreate |= !bine_cached.info.props.is_depth;
        bine_recreate |= bine_cached.info.props.is_depth &&
                    (bine_requested.props.has_stencil != bine_cached.info.props.has_stencil ||
                     bine_requested.num_bits != bine_cached.info.num_bits);
        break;
    default:
        break;
    }
    if (!bine_recreate) {
        return bine_cacheId;
    }

    ImageInfo bine_info = bine_requested;
    bine_info.resources = std::max(bine_requested.resources, bine_cached.info.resources);
    bine_info.UpdateSize();
    const ImageId bine_newId = InsertImage(bine_info);
    Image& bine_image = slot_images[bine_newId];
    if (bine_cached.HasReplacement()) {
        // The copy is guest-to-guest: use the guest image, and do not put a replacement back.
        bine_cached.suppress_replacement = true;
        DropTextureReplacement(bine_cached, "recreated as another image");
        RefreshImage(bine_cached);
        bine_cached.suppress_replacement = false;
    }
    bine_image.Content().usage = bine_cached.Content().usage;
    bine_image.Content().flags &= ~ImageFlagBits::Dirty;
    // A depth buffer made from another image is not cleared on first use.
    bine_image.info.meta_info.htile_clear_mask = 0;
    runtime.CopyColorAndDepth(&bine_cached, &bine_image);
    SetDefinedContents(bine_newId, true);
    FreeImage(bine_cacheId);
    return bine_newId;
}

std::tuple<ImageId, int, int> TextureCache::ResolveOverlap(const ImageInfo& bine_info,
                                                           BindingType bine_binding, ImageId bine_cacheId,
                                                           ImageId bine_mergedId) {
    Image& bine_cached = slot_images[bine_cacheId];
    const ImageInfo& bine_old = bine_cached.info;
    const bool bine_stale = CurrentTick() - bine_cached.tick_accessed_last > TicksBeforeRemoval;
    static const bool evict_recycled_rt = !bb_env_off("BB_RT_OVERLAP_EVICT");
    const bool bine_canEvictOverlap =
        bine_stale || (evict_recycled_rt && !bine_cached.BindingState().is_target &&
                       !bine_cached.BindingState().is_bound &&
                       (bine_cached.Content().usage.render_target ||
                        bine_cached.Content().usage.depth_target));

    if (bine_info.guest_address == bine_old.guest_address) {
        // Different block layouts at one address: most likely memory reused from a pool.
        if (bine_info.BlockDim() != bine_old.BlockDim() ||
            bine_info.num_bits * bine_info.num_samples != bine_old.num_bits * bine_old.num_samples) {
            if (bine_canEvictOverlap) {
                FreeImage(bine_cacheId);
            }
            return {bine_mergedId, -1, -1};
        }
        if (const ImageId bine_depthId = ResolveDepthOverlap(bine_info, bine_binding, bine_cacheId)) {
            return {bine_depthId, -1, -1};
        }
        // A compressed view of an uncompressed image of the same block size, or either of them
        // 3D at the same size: a new image with the old contents.
        if ((bine_info.props.is_block && !bine_old.props.is_block) ||
            (bine_info.guest_size == bine_old.guest_size &&
             (bine_info.type == Gcn::ImageType::Color3D || bine_old.type == Gcn::ImageType::Color3D))) {
            return {ExpandImage(bine_info, bine_cacheId), -1, -1};
        }
        const bool bine_onlyPow2Padding =
            bine_info.props.is_pow2 != bine_old.props.is_pow2 && bine_info.tile_mode == bine_old.tile_mode &&
            bine_info.size == bine_old.size && bine_info.pitch == bine_old.pitch && bine_info.resources.levels == 1 &&
            bine_old.resources.levels == 1 && bine_info.resources.layers == 1 && bine_old.resources.layers == 1;
        // Another format, or not larger: a view of the image.
        if (bine_info.pixel_format != bine_old.pixel_format || bine_info.guest_size <= bine_old.guest_size ||
            bine_onlyPow2Padding) {
            const ImageId bine_result = bine_mergedId ? bine_mergedId : bine_cacheId;
            const bool bine_fits =
                IsVulkanFormatCompatible(slot_images[bine_result].info.pixel_format, bine_info.pixel_format);
            return {bine_fits ? bine_result : ImageId{}, -1, -1};
        }
        // More levels or layers: expanded.
        if (bine_info.type == bine_old.type && bine_info.resources > bine_old.resources) {
            return {ExpandImage(bine_info, bine_cacheId), -1, -1};
        }
        // Larger only by its tiling: the address reused for another image.
        if (bine_info.tile_mode != bine_old.tile_mode) {
            if (bine_canEvictOverlap) {
                FreeImage(bine_cacheId);
            }
            return {bine_mergedId, -1, -1};
        }
        LOG_ERROR(Render_Vulkan,
                  "Unresolvable image overlap at {:#x}: cached {}x{}x{} {} type {} pitch {} "
                  "L{} x{} S{} tile {} bits {} block {} size {:#x} pow2 {} alt {} (unused {} "
                  "ticks); requested {}x{}x{} {} type {} pitch {} L{} x{} S{} tile {} bits {} "
                  "block {} size {:#x} pow2 {} alt {}; binding {}, merged {}",
                  bine_info.guest_address, bine_old.size.width, bine_old.size.height, bine_old.size.depth,
                  vk::to_string(bine_old.pixel_format), u64(bine_old.type), bine_old.pitch, bine_old.resources.levels,
                  bine_old.resources.layers, bine_old.num_samples, u32(bine_old.tile_mode), bine_old.num_bits,
                  bool(bine_old.props.is_block), bine_old.guest_size, bool(bine_old.props.is_pow2),
                  bine_old.alt_tile, CurrentTick() - bine_cached.tick_accessed_last, bine_info.size.width,
                  bine_info.size.height, bine_info.size.depth, vk::to_string(bine_info.pixel_format),
                  u64(bine_info.type), bine_info.pitch, bine_info.resources.levels, bine_info.resources.layers,
                  bine_info.num_samples, u32(bine_info.tile_mode), bine_info.num_bits, bool(bine_info.props.is_block),
                  bine_info.guest_size, bool(bine_info.props.is_pow2), bine_info.alt_tile, u32(bine_binding),
                  bine_mergedId.index);
        UNREACHABLE_MSG("unresolvable image overlap at the same address");
    }

    if (bine_info.guest_address > bine_old.guest_address) {
        // The requested image may be a subresource of the cached one.
        if (const s32 bine_mip = bine_info.MipOf(bine_old); bine_mip >= 0) {
            if (const s32 bine_slice = bine_info.SliceOf(bine_old, bine_mip); bine_slice >= 0) {
                return {bine_cacheId, bine_mip, bine_slice};
            }
        }
        // A chance overlap.
        if (bine_canEvictOverlap) {
            FreeImage(bine_cacheId);
        }
        return {{}, -1, -1};
    }

    // The cached image may be a subresource of the requested one.
    if (const s32 bine_mip = bine_old.MipOf(bine_info); bine_mip >= 0) {
        if (const s32 bine_slice = bine_old.SliceOf(bine_info, bine_mip); bine_slice >= 0) {
            if (bine_cached.BindingState().is_target) {
                // A part of it bound as a render target: rebound to the larger image.
                bine_cached.BindingState().needs_rebind = 1;
                if (bine_mergedId) {
                    GetImage(bine_mergedId).BindingState().is_target = 1;
                }
                FreeImage(bine_cacheId);
                return {bine_mergedId, -1, -1};
            }
            // Copied into the larger image once there is one. Both sides are guest-to-guest
            // copies: a mod's host image must not stand in for either of them.
            if (bine_mergedId) {
                Image& bine_merged = slot_images[bine_mergedId];
                for (Image* bine_image : {&bine_cached, &bine_merged}) {
                    if (bine_image->HasReplacement()) {
                        bine_image->suppress_replacement = true;
                        DropTextureReplacement(*bine_image, "merged with another guest image");
                        RefreshImage(*bine_image);
                        bine_image->suppress_replacement = false;
                    }
                }
                runtime.CopyMip(&bine_cached, &bine_merged, bine_mip, bine_slice);
                SetDefinedContents(bine_mergedId, true);
                FreeImage(bine_cacheId);
            }
        }
    }
    return {bine_mergedId, -1, -1};
}

ImageId TextureCache::ExpandImage(const ImageInfo& bine_info, ImageId bine_imageId) {
    const ImageId bine_newId = InsertImage(bine_info);
    Image& bine_source = slot_images[bine_imageId];
    Image& bine_image = slot_images[bine_newId];
    if (bine_source.HasReplacement()) {
        // The copy is guest-to-guest and of the guest's size: drop the host image first, and keep
        // the new one from installing its own until the copy is done.
        bine_source.suppress_replacement = true;
        DropTextureReplacement(bine_source, "expanded to a larger guest image");
        RefreshImage(bine_source);
        bine_source.suppress_replacement = false;
    }
    bine_image.suppress_replacement = true;
    RefreshImage(bine_image);
    runtime.CopyImage(&bine_source, &bine_image);
    SetDefinedContents(bine_newId, true);
    bine_image.suppress_replacement = false;
    if (bine_source.BindingState().is_bound || bine_source.BindingState().is_target) {
        bine_source.BindingState().needs_rebind = 1;
    }
    FreeImage(bine_imageId);
    TrackImage(bine_newId);
    return bine_newId;
}

ImageId TextureCache::FindImageLayer(VAddr bine_address, size_t bine_size, u32& bine_layer) {
    // Pass workers (binding_lane != 0) find and create images at once: the whole entry point
    // holds the cache lock (one lock: two locks taken in either order deadlocked).
    std::unique_lock draw_lock{mutex, std::defer_lock};
    if (Image::binding_lane != 0) {
        draw_lock.lock();
    }
    const Vulkan::PassDeps::NoWait no_deps_inside; // a nested lookup holds the cache lock
    ImageId bine_found{};
    ForEachImageInRegion(bine_address, bine_size, [&](ImageId bine_id, Image& bine_image) {
        const auto& bine_info = bine_image.info;
        const u32 bine_layers = bine_info.resources.layers;
        if (bine_found || bine_info.skip_levels != 0 || bine_info.resources.levels != 1 || bine_layers < 2 ||
            bine_info.guest_size % bine_layers != 0 || bine_address < bine_info.guest_address) {
            return;
        }
        const u64 bine_layerSize = bine_info.guest_size / bine_layers;
        const u64 bine_offset = bine_address - bine_info.guest_address;
        if (bine_size == bine_layerSize && bine_offset % bine_layerSize == 0 && bine_offset / bine_layerSize < bine_layers) {
            bine_layer = u32(bine_offset / bine_layerSize);
            bine_found = bine_id;
        }
    });
    return bine_found;
}

ImageId TextureCache::FindImageFromRange(VAddr bine_address, size_t bine_size, bool bine_ensureValid) {
    if (Image::binding_lane != 0 && Vulkan::PassDeps::Enabled()) {
        Vulkan::PassDeps::WaitForWriters(bine_address, std::max<u64>(bine_size, 1));
    }
    // Pass workers (binding_lane != 0) find and create images at once: the whole entry point
    // holds the cache lock (one lock: two locks taken in either order deadlocked).
    std::unique_lock draw_lock{mutex, std::defer_lock};
    if (Image::binding_lane != 0) {
        draw_lock.lock();
    }
    const Vulkan::PassDeps::NoWait no_deps_inside; // a nested lookup holds the cache lock
    ImageIds bine_candidates;
    ForEachImageInRegion(bine_address, bine_size, [&](ImageId bine_id, Image& bine_image) {
        if (bine_image.info.skip_levels != 0) {
            return; // a texture without its largest levels (the game's memory holds them all)
        }
        if (bine_image.info.guest_address == bine_address && (!bine_ensureValid || bine_image.SafeToDownload())) {
            bine_candidates.push_back(bine_id);
        }
    });
    // One candidate is taken as is (its size may differ from the buffer's a little).
    if (bine_candidates.size() == 1) {
        return bine_candidates.back();
    }
    for (const ImageId bine_id : bine_candidates) {
        if (slot_images[bine_id].info.guest_size == bine_size) {
            return bine_id;
        }
    }
    if (!bine_candidates.empty()) {
        LOG_WARNING(Render_Vulkan, "No image of exactly {:#x}+{:#x}", bine_address, bine_size);
    }
    return {};
}

void TextureCache::QueueDownload(ImageId bine_imageId) {
    std::scoped_lock bine_lk{download_mutex};
    download_images.emplace(bine_imageId);
    downloads_queued.store(true, std::memory_order_release);
}

ImageView& TextureCache::FindTexture(ImageId bine_imageId, const ImageDesc& bine_desc, ViewMemo* bine_memo,
                                     bool bine_refresh) {
    // Pass workers (binding_lane != 0) find and create images at once: the whole entry point
    // holds the cache lock (one lock: two locks taken in either order deadlocked).
    std::unique_lock draw_lock{mutex, std::defer_lock};
    if (Image::binding_lane != 0) {
        draw_lock.lock();
    }
    const Vulkan::PassDeps::NoWait no_deps_inside; // a nested lookup holds the cache lock
    Image& bine_image = slot_images[bine_imageId];
    WatchImage(bine_image, bine_refresh ? "texture (refresh)" : "texture (no refresh)");
    Vulkan::PassJournal::Note(Vulkan::PassJournal::Kind::ImageRead,
        bine_image.info.guest_address, bine_image.info.guest_size,
        reinterpret_cast<std::uintptr_t>(bine_image.backing));
    if (bine_desc.type == BindingType::Storage) {
        // Before the upload: a replacement must not be installed for an image the shader writes.
        bine_image.Content().usage.storage = 1;
        if (bine_image.HasReplacement()) {
            DropTextureReplacement(bine_image, "bound as a storage image");
            UpdateImage(bine_imageId); // the guest copy again, before the view is made
        }
        bine_image.Content().flags |= ImageFlagBits::GpuModified;
        Vulkan::PassJournal::Note(Vulkan::PassJournal::Kind::ImageWrite,
            bine_image.info.guest_address, bine_image.info.guest_size,
            reinterpret_cast<std::uintptr_t>(bine_image.backing));
        bine_image.Content().gpu_write_tick = CurrentTick();
        if (readback_linear_images && (!bine_image.info.props.is_tiled || bine_image.info.size.width <= 8) &&
            bine_image.info.guest_address != 0) {
            QueueDownload(bine_imageId);
        }
    }
    // A sampled view of the whole chain may take a partial upload (its small levels first).
    const bool bine_wholeChain = bine_desc.type == BindingType::Texture && !bine_desc.view_info.is_storage &&
                             bine_desc.view_info.range.base.level == 0 &&
                             bine_desc.view_info.range.extent.levels >= bine_image.info.resources.levels;
    if (static const bool bine_trace = bb_env("BB_PARTIAL_TRACE") != nullptr;
        bine_trace && bine_refresh && True(bine_image.Content().flags & ImageFlagBits::Dirty) &&
        bine_image.info.resources.levels >= 2 && bine_image.info.guest_size >= (512u << 10)) {
        static std::atomic<u32> bine_n{0};
        if (bine_n.fetch_add(1) < 40) {
            std::printf("Partial trace: %ux%u levels %u size %u type %u storage %d view base %u "
                        "levels %u usage rt %u st %u\n",
                        bine_image.info.size.width, bine_image.info.size.height,
                        bine_image.info.resources.levels, bine_image.info.guest_size, u32(bine_desc.type),
                        int(bine_desc.view_info.is_storage), bine_desc.view_info.range.base.level,
                        bine_desc.view_info.range.extent.levels, u32(bine_image.Content().usage.render_target),
                        u32(bine_image.Content().usage.storage));
        }
    }
    if (bine_refresh) {
        UpdateImage(bine_imageId, bine_wholeChain);
    }
    if (bine_desc.type == BindingType::Storage || bine_image.HasReplacement() ||
        bine_image.GetStateLayout() != vk::ImageLayout::eUndefined) {
        SetDefinedContents(bine_imageId, true);
    }
    // A mod file edited while the game runs: reload it on the next bind (the generation moves in
    // the 0.5 s poll), then the following draws sample the new data.
    if (bine_image.HasReplacement() &&
        bine_image.replacement->generation != TextureReplace::Generation()) {
        std::scoped_lock bine_lock{mutex};
        if (bine_image.HasReplacement() &&
            bine_image.replacement->generation != TextureReplace::Generation()) {
            ReloadTextureReplacement(bine_image);
        }
    }
    // A replaced image's views live in its replacement: the guest view memo (keyed by `backing`)
    // must not hand out a view of the guest image, whose ids may not even exist.
    if (bine_image.HasReplacement()) {
        return bine_image.FindView(bine_desc.view_info);
    }
    // Levels not uploaded yet are not sampled: the view starts at the first one there (its min
    // LOD), and no memo keeps it past the rest's upload.
    if (bine_image.Content().resident_level != 0 && bine_wholeChain) {
        ImageViewInfo bine_partial = bine_desc.view_info;
        bine_partial.min_lod = std::max<u32>(bine_partial.min_lod, u32(bine_image.Content().resident_level) * 256);
        return bine_image.FindView(bine_partial);
    }
    if (!bine_memo || BbToggle::Disabled(BbToggle::TextureViewMemo) || bine_image.Content().resident_level != 0) {
        return bine_image.FindView(bine_desc.view_info);
    }
    if (bine_memo->image_id == bine_imageId && bine_memo->backing == bine_image.backing && bine_memo->view_id) {
        return slot_image_views[bine_memo->view_id];
    }
    ImageView& bine_view = bine_image.FindView(bine_desc.view_info);
    const auto& bine_ids = bine_image.backing->image_view_ids;
    const u32 bine_last = bine_image.backing->last_view;
    bine_memo->image_id = bine_imageId;
    bine_memo->backing = bine_image.backing;
    bine_memo->view_id =
        bine_last < bine_ids.size() && &slot_image_views[bine_ids[bine_last]] == &bine_view ? bine_ids[bine_last] : bine_ids.back();
    return bine_view;
}

void TextureCache::RegisterTargetMeta(VAddr address, MetaType type, u64 image_uid, s32 clear_mask) {
    auto [meta, inserted] = surface_metas.emplace(address, MetaInfo{type, clear_mask, image_uid});
    if (!inserted) {
        // Aliases share guest clear state. Only the most recently bound target may remove it.
        if (meta.value().type != type) {
            meta.value() = MetaInfo{type, clear_mask, image_uid};
        } else {
            meta.value().image_uid = image_uid;
        }
    }
}

ImageView& TextureCache::FindRenderTarget(ImageId bine_imageId, const ImageDesc& bine_desc) {
    // Pass workers (binding_lane != 0) find and create images at once: the whole entry point
    // holds the cache lock (one lock: two locks taken in either order deadlocked).
    std::unique_lock draw_lock{mutex, std::defer_lock};
    if (Image::binding_lane != 0) {
        draw_lock.lock();
    }
    const Vulkan::PassDeps::NoWait no_deps_inside; // a nested lookup holds the cache lock
    Image& bine_image = slot_images[bine_imageId];
    BbGnmCensus::NoteGpuTarget(bine_image.info.guest_address, bine_image.info.guest_size);
    WatchImage(bine_image, "render target");
    Vulkan::PassJournal::Note(Vulkan::PassJournal::Kind::ImageRead,
        bine_image.info.guest_address, bine_image.info.guest_size,
        reinterpret_cast<std::uintptr_t>(bine_image.backing));
    if (bine_image.HasReplacement()) {
        DropTextureReplacement(bine_image, "bound as a render target");
    }
    bine_image.Content().flags |= ImageFlagBits::GpuModified;
    Vulkan::PassJournal::Note(Vulkan::PassJournal::Kind::ImageWrite,
        bine_image.info.guest_address, bine_image.info.guest_size,
        reinterpret_cast<std::uintptr_t>(bine_image.backing));
    bine_image.Content().gpu_write_tick = CurrentTick();
    if (readback_linear_images && (!bine_image.info.props.is_tiled || bine_image.info.size.width <= 8)) {
        QueueDownload(bine_imageId);
    }
    bine_image.Content().usage.render_target = 1;
    UpdateImage(bine_imageId);
    // Its metadata surfaces.
    if (const VAddr bine_cmask = bine_desc.info.meta_info.cmask_addr) {
        RegisterTargetMeta(bine_cmask, MetaType::CMask, bine_image.image_uid);
        bine_image.info.meta_info.cmask_addr = bine_cmask;
    }
    if (const VAddr bine_fmask = bine_desc.info.meta_info.fmask_addr) {
        RegisterTargetMeta(bine_fmask, MetaType::FMask, bine_image.image_uid);
        bine_image.info.meta_info.fmask_addr = bine_fmask;
    }
    ImageView& bine_view = bine_image.FindView(bine_desc.view_info, false);
    if (bine_view.image_view) {
        Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().BindTargetView(
            *bine_view.image_view, bine_image.image_uid, bine_image.info.guest_address,
            bine_image.info.guest_size);
    }
    PublishTargetViewForImage(bine_image, bine_desc, bine_view, false);
    return bine_view;
}

ImageView& TextureCache::FindDepthTarget(ImageId bine_imageId, const ImageDesc& bine_desc) {
    // Pass workers (binding_lane != 0) find and create images at once: the whole entry point
    // holds the cache lock (one lock: two locks taken in either order deadlocked).
    std::unique_lock draw_lock{mutex, std::defer_lock};
    if (Image::binding_lane != 0) {
        draw_lock.lock();
    }
    const Vulkan::PassDeps::NoWait no_deps_inside; // a nested lookup holds the cache lock
    Image& bine_image = slot_images[bine_imageId];
    BbGnmCensus::NoteGpuTarget(bine_image.info.guest_address, bine_image.info.guest_size);
    WatchImage(bine_image, "depth target");
    Vulkan::PassJournal::Note(Vulkan::PassJournal::Kind::ImageRead,
        bine_image.info.guest_address, bine_image.info.guest_size,
        reinterpret_cast<std::uintptr_t>(bine_image.backing));
    if (bine_image.HasReplacement()) {
        DropTextureReplacement(bine_image, "bound as a depth target");
    }
    bine_image.Content().flags |= ImageFlagBits::GpuModified;
    Vulkan::PassJournal::Note(Vulkan::PassJournal::Kind::ImageWrite,
        bine_image.info.guest_address, bine_image.info.guest_size,
        reinterpret_cast<std::uintptr_t>(bine_image.backing));
    bine_image.Content().gpu_write_tick = CurrentTick();
    bine_image.Content().usage.depth_target = 1;
    UpdateImage(bine_imageId);
    if (const VAddr bine_htile = bine_desc.info.meta_info.htile_addr) {
        RegisterTargetMeta(bine_htile, MetaType::HTile, bine_image.image_uid,
                           bine_image.info.meta_info.htile_clear_mask);
        bine_image.info.meta_info.htile_addr = bine_htile;
    }
    // The stencil surface: an image of its own (a placeholder of no format) linked to the depth.
    if (bine_desc.info.stencil_addr != 0) {
        ImageId bine_stencilId{};
        ForEachImageInRegion(bine_desc.info.stencil_addr, bine_desc.info.stencil_size,
                             [&](ImageId bine_id, Image& bine_candidate) {
                                 if (bine_candidate.info.guest_address == bine_desc.info.stencil_addr) {
                                     bine_stencilId = bine_id;
                                 }
                             });
        if (!bine_stencilId) {
            ImageInfo bine_info{};
            bine_info.guest_address = bine_desc.info.stencil_addr;
            bine_info.guest_size = bine_desc.info.stencil_size;
            bine_info.size = bine_desc.info.size;
            bine_stencilId = InsertImage(bine_info);
        }
        Image& bine_stencil = slot_images[bine_stencilId];
        TouchImage(bine_stencil);
        bine_stencil.AssociateDepth(bine_imageId, bine_image.image_uid);
    }
    ImageView& bine_view = bine_image.FindView(bine_desc.view_info, false);
    if (bine_view.image_view) {
        Vulkan::GameVkDirect::GlobalAttachmentContentsTracker().BindTargetView(
            *bine_view.image_view, bine_image.image_uid, bine_image.info.guest_address,
            bine_image.info.guest_size);
    }
    PublishTargetViewForImage(bine_image, bine_desc, bine_view, true);
    return bine_view;
}

ImageId TextureCache::GetAssociatedDepth(Image& bine_image) {
    if (!bine_image.depth_id) {
        return {};
    }
    if (slot_images.is_allocated(bine_image.depth_id)) {
        const Image& bine_depth = slot_images[bine_image.depth_id];
        if (bine_depth.image_uid == bine_image.depth_uid && True(bine_depth.cache_flags & ImageFlagBits::Registered)) {
            return bine_image.depth_id;
        }
    }
    bine_image.DisassociateDepth(); // that depth image is gone
    return {};
}

vk::Sampler TextureCache::GetSampler(const Gcn::Sampler& bine_sampler,
                                     Gcn::BorderColorBuffer bine_borderColorBase, bool bine_isDepth,
                                     float bine_extraLodBias) {
    struct SamplerMemo {
        std::array<u64, 2> words{};
        const TextureCache* cache = nullptr;
        u64 tick = ~0ull;
        u32 bias = 0;
        bool depth = false;
        vk::Sampler handle{};
    };
    static constexpr u32 kSamplerMemoSlots = 256;
    static thread_local std::unique_ptr<std::array<SamplerMemo, kSamplerMemoSlots>> memo_slots;
    if (!memo_slots) {
        memo_slots = std::make_unique<std::array<SamplerMemo, kSamplerMemoSlots>>();
    }
    std::array<u64, 2> words{};
    std::memcpy(words.data(), &bine_sampler, sizeof(words));
    const u32 bias_bits = std::bit_cast<u32>(bine_extraLodBias);
    const u64 slot_hash =
        ((words[0] * 0x9E3779B97F4A7C15ull) ^ (words[1] * 0xBF58476D1CE4E5B9ull) ^
         (u64(bias_bits) << 1) ^ u64(bine_isDepth)) >>
        56;
    auto& memo = (*memo_slots)[slot_hash & (kSamplerMemoSlots - 1)];
    if (memo.cache == this && memo.tick == gc_tick && memo.words[0] == words[0] &&
        memo.words[1] == words[1] && memo.bias == bias_bits &&
        memo.depth == bine_isDepth && memo.handle) {
        return memo.handle;
    }
    // Compare and plain uses of one S# need samplers of their own, so do other LOD biases.
    const u64 bine_key = HashCombine(HashCombine(XXH3_64bits(&bine_sampler, sizeof(bine_sampler)), bine_isDepth),
                                u64(bias_bits));
    std::scoped_lock bine_lock{samplers_mutex};
    const auto [it, created] =
        samplers.try_emplace(bine_key, instance, bine_sampler, bine_borderColorBase, bine_isDepth, bine_extraLodBias);
    if (created) {
        it.value().lru_id = sampler_lru.Insert(bine_key, gc_tick);
    } else {
        sampler_lru.Touch(it->second.lru_id, gc_tick);
    }
    const vk::Sampler handle = it->second.Handle();
    memo = {words, this, gc_tick, bias_bits, bine_isDepth, handle};
    return handle;
}

} // namespace VideoCore

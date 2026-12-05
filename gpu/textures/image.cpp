// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "textures/image.h"

#include "games/game_profile.h"
#include "vulkan/instance.h"
#include "textures/image_spares.h"
#include "shim/bb_env.h"
#include "render/runtime.h"
#include "render/v2_ready.h"
#include "render/gcn_to_vk.h"
#include "common/assert.h"
#include "bbport_toggles.h"

#include <vk_mem_alloc.h>
#include <fmt/format.h>

#include <vector>
#include <utility>
#include <unordered_map>
#include <string>
#include <mutex>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <atomic>
#include <array>
#include <algorithm>

namespace VideoCore {

namespace {

[[nodiscard]] bool TransitionRequired(const Image::State& current, vk::ImageLayout next_layout,
                                      vk::AccessFlags2 next_access) noexcept {
    vk::AccessFlags2 write_bits = vk::AccessFlagBits2::eMemoryWrite |
                                  vk::AccessFlagBits2::eShaderWrite |
                                  vk::AccessFlagBits2::eTransferWrite;
    if (Vulkan::V2Ready::DccBarrierFixEnabled()) {
        write_bits |= vk::AccessFlagBits2::eColorAttachmentWrite |
                      vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
    }
    const bool has_pending_write = (current.access_mask & write_bits) != vk::AccessFlags2{};
    return has_pending_write || current.access_mask != next_access || current.layout != next_layout;
}

void EmitImageBarrier(Image::Barriers& out, vk::Image img, vk::ImageAspectFlags aspect,
                      const Image::State& from, const Image::State& to, u32 base_mip,
                      u32 mip_count, u32 base_layer, u32 layer_count) {
    vk::ImageMemoryBarrier2 entry{};
    entry.image = img;
    entry.oldLayout = from.layout;
    entry.newLayout = to.layout;
    entry.srcStageMask = from.pl_stage;
    entry.srcAccessMask = from.access_mask;
    entry.dstStageMask = to.pl_stage;
    entry.dstAccessMask = to.access_mask;
    entry.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    entry.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    entry.subresourceRange.aspectMask = aspect;
    entry.subresourceRange.baseMipLevel = base_mip;
    entry.subresourceRange.levelCount = mip_count;
    entry.subresourceRange.baseArrayLayer = base_layer;
    entry.subresourceRange.layerCount = layer_count;
    out.push_back(entry);
}

[[nodiscard]] vk::FormatFeatureFlags2 DeriveRequiredFeatures(vk::ImageUsageFlags usage) noexcept {
    vk::FormatFeatureFlags2 mask{};
    if (usage & vk::ImageUsageFlagBits::eTransferSrc) {
        mask |= vk::FormatFeatureFlagBits2::eTransferSrc;
    }
    if (usage & vk::ImageUsageFlagBits::eTransferDst) {
        mask |= vk::FormatFeatureFlagBits2::eTransferDst;
    }
    if (usage & vk::ImageUsageFlagBits::eSampled) {
        mask |= vk::FormatFeatureFlagBits2::eSampledImage;
    }
    if (usage & vk::ImageUsageFlagBits::eColorAttachment) {
        mask |= vk::FormatFeatureFlagBits2::eColorAttachment;
    }
    if (usage & vk::ImageUsageFlagBits::eDepthStencilAttachment) {
        mask |= vk::FormatFeatureFlagBits2::eDepthStencilAttachment;
    }
    return mask;
}

[[nodiscard]] vk::ImageType TranslateImageType(Gcn::ImageType gcn_type) {
    if (gcn_type == Gcn::ImageType::Color1D || gcn_type == Gcn::ImageType::Color1DArray) {
        return vk::ImageType::e1D;
    }
    if (gcn_type == Gcn::ImageType::Color2D || gcn_type == Gcn::ImageType::Color2DMsaa ||
        gcn_type == Gcn::ImageType::Color2DArray) {
        return vk::ImageType::e2D;
    }
    if (gcn_type == Gcn::ImageType::Color3D) {
        return vk::ImageType::e3D;
    }
    UNREACHABLE_MSG("image type {}", static_cast<u64>(gcn_type));
}

[[nodiscard]] vk::DeviceSize DedicatedAllocationThreshold() {
    static const vk::DeviceSize threshold = [] {
        const char* env = bb_env("BB_VMA_DEDICATED_MB");
        return vk::DeviceSize{env ? std::strtoull(env, nullptr, 10) : 4ull} << 20;
    }();
    return threshold;
}

struct RecycledImage {
    vk::DeviceSize bytes{0};
    vk::Image image{};
    VmaAllocation allocation{};
    VmaAllocator allocator{};
    u32 view_format_count{0};
    std::array<vk::Format, HostImage::MaxViewFormats> view_formats{};
    vk::ImageCreateInfo create_info{};
    std::chrono::steady_clock::time_point retired_at{};
};

std::mutex g_pool_mutex;
std::vector<RecycledImage> g_recycled_pool;
vk::DeviceSize g_recycled_total_bytes = 0;
u64 g_recycle_hits = 0;

[[nodiscard]] vk::DeviceSize RecyclePoolLimit() {
    static const vk::DeviceSize limit = [] {
        const char* env = bb_env("BB_IMAGE_RECYCLE_MB");
        return vk::DeviceSize{env && *env ? std::strtoull(env, nullptr, 10) : 256ull} << 20;
    }();
    return limit;
}

[[nodiscard]] std::chrono::seconds RecycleMaxAge() {
    static const std::chrono::seconds ttl = [] {
        const char* env = bb_env("BB_IMAGE_RECYCLE_SECONDS");
        return std::chrono::seconds{env && *env ? std::strtoull(env, nullptr, 10) : 90ull};
    }();
    return ttl;
}

[[nodiscard]] bool CreateInfosMatch(const vk::ImageCreateInfo& a,
                                    std::span<const vk::Format> a_views,
                                    const vk::ImageCreateInfo& b,
                                    std::span<const vk::Format> b_views) {
    if (a.pNext || b.pNext || !std::ranges::equal(a_views, b_views)) {
        return false;
    }
    return std::tie(a.flags, a.imageType, a.format, a.extent, a.mipLevels, a.arrayLayers,
                    a.samples, a.tiling, a.usage, a.sharingMode) ==
           std::tie(b.flags, b.imageType, b.format, b.extent, b.mipLevels, b.arrayLayers,
                    b.samples, b.tiling, b.usage, b.sharingMode);
}

void EvictPoolDownToLocked(vk::DeviceSize target_bytes) {
    const auto now = std::chrono::steady_clock::now();
    const auto ttl = RecycleMaxAge();
    std::size_t evict_count = 0;
    vk::DeviceSize remaining = g_recycled_total_bytes;
    while (evict_count < g_recycled_pool.size() &&
           (remaining > target_bytes || (now - g_recycled_pool[evict_count].retired_at) > ttl)) {
        remaining -= g_recycled_pool[evict_count].bytes;
        ++evict_count;
    }
    for (std::size_t idx = 0; idx < evict_count; ++idx) {
        BbStats::vk_image_bytes.fetch_sub(g_recycled_pool[idx].bytes, std::memory_order_relaxed);
        vmaDestroyImage(g_recycled_pool[idx].allocator, g_recycled_pool[idx].image,
                        g_recycled_pool[idx].allocation);
    }
    g_recycled_pool.erase(g_recycled_pool.begin(),
                          g_recycled_pool.begin() + static_cast<std::ptrdiff_t>(evict_count));
    g_recycled_total_bytes = remaining;
}

void RecordBarrierDiagnostics(const ImageInfo& info, bool is_partial, bool was_empty,
                              const std::optional<SubresourceRange>& range) {
    struct Entry {
        u64 calls = 0;
        u64 partial = 0;
        u64 visited = 0;
        u64 fills = 0;
        std::string label;
    };
    static std::mutex diag_mutex;
    static std::unordered_map<u64, Entry> entries;
    static auto last_flush = std::chrono::steady_clock::now();

    std::scoped_lock lk{diag_mutex};
    const u64 key = info.guest_address ^ (static_cast<u64>(info.resources.layers) << 48);
    auto& row = entries[key];
    if (row.label.empty()) {
        row.label = fmt::format("{:#x} {}x{}x{} {} levels {} layers {} type {}", info.guest_address,
                                info.size.width, info.size.height, info.size.depth,
                                vk::to_string(info.pixel_format), info.resources.levels,
                                info.resources.layers, static_cast<u32>(info.type));
    }
    ++row.calls;
    row.partial += is_partial ? 1u : 0u;
    const u64 total_parts = static_cast<u64>(info.resources.levels) * info.resources.layers;
    row.fills += was_empty ? total_parts : 0u;
    row.visited += is_partial ? static_cast<u64>(range->extent.levels) * range->extent.layers
                              : total_parts;

    const auto now = std::chrono::steady_clock::now();
    if (now - last_flush <= std::chrono::seconds{10}) {
        return;
    }
    last_flush = now;
    std::vector<std::pair<u64, const Entry*>> ranked;
    ranked.reserve(entries.size());
    for (const auto& [unused, e] : entries) {
        ranked.emplace_back(e.visited + e.fills, &e);
    }
    std::ranges::sort(ranked, std::greater{}, &std::pair<u64, const Entry*>::first);
    std::printf("Barrier stats (10 s, subresource walks):\n");
    for (std::size_t idx = 0; idx < ranked.size() && idx < 10; ++idx) {
        const Entry& e = *ranked[idx].second;
        std::printf("  %s: %llu calls (%llu partial), %llu visited, %llu filled\n",
                    e.label.c_str(), static_cast<unsigned long long>(e.calls),
                    static_cast<unsigned long long>(e.partial),
                    static_cast<unsigned long long>(e.visited),
                    static_cast<unsigned long long>(e.fills));
    }
    entries.clear();
}

template <typename InfoVec, typename IdVec>
ImageView& LookupOrInsertView(const Vulkan::Instance& vk_instance,
                              Common::SlotVector<ImageView>& pool, const Image& owner,
                              const ImageViewInfo& key, InfoVec& infos, IdVec& ids,
                              u32& cached_idx) {
    if (cached_idx < infos.size() && infos[cached_idx] == key) {
        return pool[ids[cached_idx]];
    }
    if (const auto it = std::ranges::find(infos, key); it != infos.end()) {
        cached_idx = static_cast<u32>(it - infos.begin());
        return pool[ids[cached_idx]];
    }
    const ImageViewId id = pool.insert(vk_instance, key, owner);
    pool[id].self_id = id;
    infos.push_back(key);
    ids.push_back(id);
    cached_idx = static_cast<u32>(ids.size() - 1);
    return pool[id];
}

} // namespace

Common::IncrementalIdProvider<u64> Image::next_uid{};

void HostImage::TrimRecycled(vk::DeviceSize keep_bytes) {
    std::scoped_lock lk{g_pool_mutex};
    EvictPoolDownToLocked(keep_bytes);
}

HostImage::~HostImage() {
    Destroy();
}

HostImage::HostImage(HostImage&& rhs) noexcept {
    *this = std::move(rhs);
}

HostImage& HostImage::operator=(HostImage&& rhs) noexcept {
    if (this == &rhs) {
        return *this;
    }
    Destroy();
    device = rhs.device;
    allocator = std::exchange(rhs.allocator, VK_NULL_HANDLE);
    image = std::exchange(rhs.image, VK_NULL_HANDLE);
    allocation = std::exchange(rhs.allocation, VK_NULL_HANDLE);
    size_bytes = std::exchange(rhs.size_bytes, 0);
    view_format_count = std::exchange(rhs.view_format_count, 0);
    image_ci = rhs.image_ci;
    view_formats = rhs.view_formats;
    recyclable = rhs.recyclable;
    return *this;
}

void HostImage::Create(const vk::ImageCreateInfo& create_info,
                       std::span<const vk::Format> allowed_view_formats) {
    ASSERT(!image);
    image_ci = create_info;
    image_ci.pNext = nullptr;
    view_formats.fill(vk::Format::eUndefined);
    view_format_count =
        static_cast<u32>(std::min<std::size_t>(view_formats.size(), allowed_view_formats.size()));
    std::copy_n(allowed_view_formats.begin(), view_format_count, view_formats.begin());

    if (recyclable && RecyclePoolLimit() != 0) {
        std::scoped_lock lk{g_pool_mutex};
        for (std::size_t idx = g_recycled_pool.size(); idx-- > 0;) {
            auto& entry = g_recycled_pool[idx];
            if (entry.allocator != allocator ||
                !CreateInfosMatch(entry.create_info,
                                  {entry.view_formats.data(), entry.view_format_count}, image_ci,
                                  ViewFormats())) {
                continue;
            }
            allocation = entry.allocation;
            image = entry.image;
            size_bytes = entry.bytes;
            g_recycled_total_bytes -= entry.bytes;
            g_recycled_pool.erase(g_recycled_pool.begin() + static_cast<std::ptrdiff_t>(idx));
            if (++g_recycle_hits == 1 || g_recycle_hits % 256 == 0) {
                std::printf("Texture cache: %llu images made again from freed ones (%llu MiB "
                            "kept for that)\n",
                            static_cast<unsigned long long>(g_recycle_hits),
                            static_cast<unsigned long long>(g_recycled_total_bytes >> 20));
            }
            return;
        }
    }

    vk::ImageCreateInfo local_ci = image_ci;
    vk::ImageFormatListCreateInfo fmt_list{};
    if (view_format_count > 0) {
        fmt_list.viewFormatCount = view_format_count;
        fmt_list.pViewFormats = view_formats.data();
        local_ci.pNext = &fmt_list;
    }
    if (recyclable && device && ImageSpares::Take(allocator, local_ci, image, allocation, size_bytes)) {
        return;
    }

    const VmaAllocationCreateFlags dedicated_flag =
        ImageSpares::MemoryFlags(device, local_ci) & VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    VmaAllocationCreateInfo vma_ci{};
    vma_ci.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | dedicated_flag;
    vma_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    const VkImageCreateInfo raw_ci = local_ci;
    VkImage raw_img{};
    VmaAllocationInfo vma_info{};
    BbStats::VkMemTimer timer{BbStats::t_vk_alloc, BbStats::n_vk_alloc};

    const auto ns_between = [](auto start, auto stop) -> u64 {
        return static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
    };
    const auto t0 = std::chrono::steady_clock::now();
    VkResult res = VK_SUCCESS;
    const bool split_steps = static_cast<bool>(device);
    if (split_steps) {
        res = static_cast<VkResult>(
            device.createImage(&local_ci, nullptr, reinterpret_cast<vk::Image*>(&raw_img)));
    } else {
        res = vmaCreateImage(allocator, &raw_ci, &vma_ci, &raw_img, &allocation, &vma_info);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (split_steps && res == VK_SUCCESS) {
        VmaAllocationCreateInfo split_vma = vma_ci;
        split_vma.usage = VMA_MEMORY_USAGE_GPU_ONLY;
        res = vmaAllocateMemoryForImage(allocator, raw_img, &split_vma, &allocation, &vma_info);
        if (res != VK_SUCCESS) {
            device.destroyImage(vk::Image{raw_img});
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (split_steps && res == VK_SUCCESS) {
        res = vmaBindImageMemory(allocator, allocation, raw_img);
    }
    const auto t3 = std::chrono::steady_clock::now();

    BbStats::t_img_create.fetch_add(ns_between(t0, t1), std::memory_order_relaxed);
    BbStats::t_img_alloc.fetch_add(ns_between(t1, t2), std::memory_order_relaxed);
    BbStats::t_img_bind.fetch_add(ns_between(t2, t3), std::memory_order_relaxed);

    static const u64 slow_threshold_us = [] {
        const char* env = bb_env("BB_SLOW_BIND_LOG");
        return env ? std::strtoull(env, nullptr, 10) : 0ull;
    }();
    if (slow_threshold_us != 0 && ns_between(t1, t3) > slow_threshold_us * 1000ull) {
        std::printf("Slow image: %ux%ux%u %u levels %u layers format %d usage %#x, %llu KiB%s: "
                    "memory %.1f ms, bind %.1f ms\n",
                    image_ci.extent.width, image_ci.extent.height, image_ci.extent.depth,
                    image_ci.mipLevels, image_ci.arrayLayers, static_cast<int>(image_ci.format),
                    static_cast<u32>(static_cast<VkImageUsageFlags>(image_ci.usage)),
                    static_cast<unsigned long long>(vma_info.size >> 10),
                    dedicated_flag ? " dedicated" : "", ns_between(t1, t2) / 1e6,
                    ns_between(t2, t3) / 1e6);
    }
    ASSERT_MSG(res == VK_SUCCESS, "image allocation: {}", vk::to_string(vk::Result{res}));
    image = raw_img;
    size_bytes = vma_info.size;
    BbStats::image_new_bytes.fetch_add(size_bytes, std::memory_order_relaxed);
    BbStats::vk_image_bytes.fetch_add(size_bytes, std::memory_order_relaxed);
    if (recyclable && device) {
        ImageSpares::NoteMade(local_ci, size_bytes);
    }
}

u32 ImageSpares::MemoryFlags(vk::Device device, const vk::ImageCreateInfo& ci) {
    VmaAllocationCreateFlags flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
    const vk::DeviceSize cutoff = DedicatedAllocationThreshold();
    if (device && cutoff != 0) {
        vk::DeviceImageMemoryRequirements req{};
        req.pCreateInfo = &ci;
        if (device.getImageMemoryRequirements(req).memoryRequirements.size >= cutoff) {
            flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        }
    }
    return flags;
}

void HostImage::Destroy() {
    if (!image) {
        return;
    }
    const vk::DeviceSize pool_cap = RecyclePoolLimit();
    if (recyclable && pool_cap != 0 && size_bytes <= pool_cap) {
        std::scoped_lock lk{g_pool_mutex};
        g_recycled_pool.push_back(RecycledImage{
            .bytes = size_bytes,
            .image = image,
            .allocation = allocation,
            .allocator = allocator,
            .view_format_count = view_format_count,
            .view_formats = view_formats,
            .create_info = image_ci,
            .retired_at = std::chrono::steady_clock::now(),
        });
        g_recycled_total_bytes += size_bytes;
        EvictPoolDownToLocked(pool_cap);
        image = vk::Image{};
        allocation = {};
        return;
    }
    BbStats::vk_image_bytes.fetch_sub(size_bytes, std::memory_order_relaxed);
    BbStats::VkMemTimer timer{BbStats::t_vk_free, BbStats::n_vk_free};
    vmaDestroyImage(allocator, image, allocation);
    image = vk::Image{};
    allocation = {};
}

vk::ImageUsageFlags ComputeImageUsage(const ImageInfo& info, bool feedback_loop_supported,
                                      bool dcc_rt) {
    vk::ImageUsageFlags flags = vk::ImageUsageFlagBits::eTransferSrc |
                                vk::ImageUsageFlagBits::eTransferDst |
                                vk::ImageUsageFlagBits::eSampled;
    if (info.props.is_depth) {
        return flags | vk::ImageUsageFlagBits::eDepthStencilAttachment;
    }
    if (info.props.is_block) {
        return flags | vk::ImageUsageFlagBits::eStorage;
    }
    flags |= vk::ImageUsageFlagBits::eColorAttachment;
    if (!dcc_rt) {
        flags |= vk::ImageUsageFlagBits::eStorage;
        if (feedback_loop_supported) {
            flags |= vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT;
        }
    }
    return flags;
}

ImageCreateSetup ComputeImageCreateSetup(const ImageInfo& info, vk::Format resolved_format,
                                         bool feedback_loop_supported,
                                         bool is_2d_view_of_3d_supported,
                                         bool is_block_texel_view_supported, bool dcc_rt) {
    ImageCreateSetup out{};
    out.usage_flags = ComputeImageUsage(info, feedback_loop_supported, dcc_rt);
    if (info.props.is_block && is_block_texel_view_supported) {
        out.create_flags |= vk::ImageCreateFlagBits::eBlockTexelViewCompatible;
    }
    if (info.props.is_volume) {
        out.create_flags |= vk::ImageCreateFlagBits::e2DArrayCompatible;
        if (is_2d_view_of_3d_supported) {
            out.create_flags |= vk::ImageCreateFlagBits::e2DViewCompatibleEXT;
        }
    }
    if (info.props.is_depth || info.props.is_block || !dcc_rt) {
        out.create_flags |=
            vk::ImageCreateFlagBits::eExtendedUsage | vk::ImageCreateFlagBits::eMutableFormat;
        return out;
    }
    const auto allow_pair = [&](vk::Format fmt_a, vk::Format fmt_b) {
        out.create_flags |= vk::ImageCreateFlagBits::eMutableFormat;
        out.view_format_count = 2;
        out.view_formats[0] = fmt_a;
        out.view_formats[1] = fmt_b;
    };
    if (resolved_format == vk::Format::eR8G8B8A8Srgb ||
        resolved_format == vk::Format::eR8G8B8A8Unorm) {
        allow_pair(vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8B8A8Srgb);
    } else if (resolved_format == vk::Format::eB8G8R8A8Srgb ||
               resolved_format == vk::Format::eB8G8R8A8Unorm) {
        allow_pair(vk::Format::eB8G8R8A8Unorm, vk::Format::eB8G8R8A8Srgb);
    }
    return out;
}

bool IsViewFormatAllowed(const HostImage& image, vk::Format view_format) {
    if (view_format == image.image_ci.format) {
        return true;
    }
    if (!(image.image_ci.flags & vk::ImageCreateFlagBits::eMutableFormat)) {
        return false;
    }
    const auto allowed = image.ViewFormats();
    return allowed.empty() || std::ranges::find(allowed, view_format) != allowed.end();
}

[[nodiscard]] vk::ImageCreateInfo MakeHostBackingCreateInfo(
    const ImageInfo& info, const ImageCreateSetup& setup, vk::Format chosen_fmt,
    vk::ImageType chosen_type, vk::SampleCountFlags supported_samples,
    vk::ImageUsageFlags usage_flags) {
    vk::ImageCreateInfo ci{};
    ci.initialLayout = vk::ImageLayout::eUndefined;
    ci.usage = usage_flags;
    ci.tiling = vk::ImageTiling::eOptimal;
    ci.samples = Vulkan::GcnToVk::NumSamples(info.num_samples, supported_samples);
    ci.arrayLayers = info.resources.layers;
    ci.mipLevels = info.resources.levels;
    ci.extent = vk::Extent3D{info.size.width, info.size.height, info.size.depth};
    ci.format = chosen_fmt;
    ci.imageType = chosen_type;
    ci.flags = setup.create_flags;
    return ci;
}

Image::Image(const Vulkan::Instance& instance, Vulkan::Runtime& rt,
             Common::SlotVector<ImageView>& views_pool, const ImageInfo& desc)
    : guest_begin{desc.guest_address},
      guest_end{desc.guest_address + desc.guest_size},
      info{desc},
      guest_info{desc},
      runtime{&rt},
      slot_image_views{&views_pool} {
    BbStats::Timer timer{BbStats::t_image_create};
    if (info.pixel_format == vk::Format::eUndefined) {
        return;
    }
    image_uid = next_uid.Next();
    ASSERT(info.resources.levels <= Content().mip_hashes.size());

    // Keep BB_IMAGE_DCC_RT off by default unless explicitly opted in (=1 or game profile
    // default): on RDNA3 multi-MRT + compute workloads, CB DCC transitions and storage/mutable
    // backing promotions outweigh bandwidth savings unless explicitly requested.
    const bool enable_dcc_rt = bb_env_on("BB_IMAGE_DCC_RT") != 0;
    const bool has_feedback = instance.IsAttachmentFeedbackLoopLayoutSupported();
    usage_flags = ComputeImageUsage(info, has_feedback, enable_dcc_rt);
    format_features = DeriveRequiredFeatures(usage_flags);
    if (info.props.is_depth) {
        aspect_mask = vk::ImageAspectFlagBits::eDepth |
                      (info.props.has_stencil ? vk::ImageAspectFlagBits::eStencil
                                              : vk::ImageAspectFlags{});
    }

    const vk::Format chosen_fmt = instance.GetSupportedFormat(info.pixel_format, format_features);
    const ImageCreateSetup setup = ComputeImageCreateSetup(
        info, chosen_fmt, has_feedback, instance.Is2dViewOf3dSupported(),
        instance.IsBlockTexelViewSupported(), enable_dcc_rt);
    const vk::ImageType chosen_type = TranslateImageType(info.type);

    auto probe_props = [&] {
        return instance.GetImageFormatProperties(chosen_fmt, chosen_type,
                                                 vk::ImageTiling::eOptimal, usage_flags,
                                                 setup.create_flags);
    };
    auto fmt_props = probe_props();
    if (fmt_props.result == vk::Result::eErrorFormatNotSupported &&
        (usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        usage_flags &= ~vk::ImageUsageFlagBits::eStorage;
        fmt_props = probe_props();
        if (fmt_props.result == vk::Result::eSuccess) {
            static std::atomic<int> storage_warn_count{0};
            if (storage_warn_count.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_WARNING(Render_Vulkan,
                            "image format {} type {}: no storage use on this driver, made without it",
                            vk::to_string(chosen_fmt), vk::to_string(chosen_type));
            }
        }
    }
    if (fmt_props.result == vk::Result::eErrorFormatNotSupported) {
        LOG_ERROR(Render_Vulkan, "image format {} type {} unsupported (flags {}, usage {})",
                  vk::to_string(chosen_fmt), vk::to_string(chosen_type),
                  vk::to_string(setup.create_flags), vk::to_string(usage_flags));
    }
    supported_samples = fmt_props.result == vk::Result::eSuccess
                            ? fmt_props.value.imageFormatProperties.sampleCounts
                            : vk::SampleCountFlagBits::e1;

    backing = &backing_images.emplace_back();
    backing->num_samples = info.num_samples;
    backing->image = HostImage{instance.GetDevice(), instance.GetAllocator()};
    backing->image.recyclable = true;
    backing->image.Create(
        MakeHostBackingCreateInfo(info, setup, chosen_fmt, chosen_type, supported_samples,
                                  usage_flags),
        setup.ViewFormats());

    const std::string debug_label = fmt::format(
        "image {}x{}x{} {} {} {:#x}+{:#x} L{} M{} S{}", info.size.width, info.size.height,
        info.size.depth, Gcn::NameOf(info.tile_mode), vk::to_string(info.pixel_format),
        info.guest_address, info.guest_size, info.resources.layers, info.resources.levels,
        info.num_samples);
    Vulkan::SetObjectName(instance.GetDevice(), GetImage(), "{}", debug_label);
}

Image::~Image() = default;

ImageView& Image::FindView(const ImageViewInfo& view_info, bool ensure_guest_samples) {
    static std::recursive_mutex view_lock_mutex;
    std::scoped_lock lk{view_lock_mutex};

    if (ensure_guest_samples && !replacement &&
        (backing->num_samples > 1) != (info.num_samples > 1)) {
        runtime->SetBackingSamples(this, info.num_samples);
    }

    if (replacement) {
        ImageViewInfo clamped = view_info;
        clamped.type = Gcn::ImageType::Color2D;
        clamped.format = replacement->format;
        const u32 last_level = replacement->levels - 1u;
        clamped.range.base.layer = 0u;
        clamped.range.extent.layers = 1u;
        clamped.range.base.level = std::min(clamped.range.base.level, last_level);
        clamped.range.extent.levels =
            std::min(clamped.range.extent.levels, replacement->levels - clamped.range.base.level);
        if (clamped.min_lod != 0u) {
            clamped.min_lod = std::min(clamped.min_lod, last_level * 256u);
        }
        return LookupOrInsertView(runtime->GetInstance(), *slot_image_views, *this, clamped,
                                  replacement->view_infos, replacement->view_ids,
                                  replacement->last_view);
    }

    ImageViewInfo resolved = view_info;
    if (!info.props.is_depth && !info.props.is_block) {
        const vk::ImageUsageFlags want_storage =
            (view_info.is_storage && !(usage_flags & vk::ImageUsageFlagBits::eStorage))
                ? vk::ImageUsageFlagBits::eStorage
                : vk::ImageUsageFlags{};
        const vk::Format target_fmt =
            runtime->GetInstance().GetSupportedFormat(view_info.format, format_features);
        const bool need_mutable = !IsViewFormatAllowed(backing->image, target_fmt);
        if ((want_storage || need_mutable) &&
            !runtime->EnsureBackingUsage(this, want_storage, need_mutable)) {
            if (want_storage && !(usage_flags & vk::ImageUsageFlagBits::eStorage)) {
                resolved.is_storage = false;
            }
            if (need_mutable && !IsViewFormatAllowed(backing->image, target_fmt)) {
                resolved.format = backing->image.image_ci.format;
            }
        }
    }

    return LookupOrInsertView(runtime->GetInstance(), *slot_image_views, *this, resolved,
                              backing->image_view_infos, backing->image_view_ids,
                              backing->last_view);
}

void Image::GetBarriers(Barriers& out, vk::ImageLayout dst_layout, vk::AccessFlags2 dst_mask,
                        vk::PipelineStageFlags2 dst_stage, std::optional<SubresourceRange> range) {
    const std::size_t initial_barriers = out.size();
    const State next_state{dst_layout, dst_stage, dst_mask};

    if (replacement) {
        const State prev_state{replacement->state_layout, replacement->state_stage,
                               replacement->state_access};
        if (TransitionRequired(prev_state, dst_layout, dst_mask)) {
            EmitImageBarrier(out, GetImage(), vk::ImageAspectFlagBits::eColor, prev_state,
                             next_state, 0u, VK_REMAINING_MIP_LEVELS, 0u,
                             VK_REMAINING_ARRAY_LAYERS);
        }
        replacement->state_layout = dst_layout;
        replacement->state_access = dst_mask;
        replacement->state_stage = dst_stage;
        BumpImageStateEpoch();
        return;
    }

    std::unique_lock<std::recursive_mutex> state_lock;
    if (tls_shadows == nullptr && backing_state_locking) {
        state_lock = std::unique_lock{backing_state_mutex};
    }

    LayoutState* holder = backing;
    if (tls_shadows != nullptr) {
        bool created = false;
        holder = &Shadow(next_state, created);
        if (created) {
            BumpImageStateEpoch();
            return;
        }
    }

    auto& full_state = holder->state;
    auto& sub_states = holder->subresource_states;
    const bool partial_span =
        range.has_value() && (range->base != SubresourceBase{} || range->extent != info.resources);

    if (!partial_span && sub_states.empty()) {
        holder->settled = false;
        const bool need_barrier = TransitionRequired(full_state, dst_layout, dst_mask);
        const bool dirty_state = need_barrier || !(full_state == next_state);
        if (need_barrier) {
            EmitImageBarrier(out, GetImage(), aspect_mask, full_state, next_state, 0u,
                             VK_REMAINING_MIP_LEVELS, 0u, VK_REMAINING_ARRAY_LAYERS);
        }
        full_state = next_state;
        if (dirty_state) {
            BumpImageStateEpoch();
        }
        return;
    }

    const u32 layer_cnt = info.resources.layers;
    static const bool track_stats = bb_env_on("BB_BARRIER_STATS");
    const bool empty_before = sub_states.empty();
    if (track_stats) {
        RecordBarrierDiagnostics(info, partial_span, empty_before, range);
    }
    if (empty_before) {
        sub_states.assign(static_cast<std::size_t>(info.resources.levels) * layer_cnt, full_state);
    }

    const SubresourceRange span = partial_span ? *range : SubresourceRange{{}, info.resources};
    const bool matches_settled =
        holder->settled && holder->settled_state == next_state &&
        (holder->settled_uniform || holder->settled_range == span) &&
        !TransitionRequired(next_state, dst_layout, dst_mask);
    if (matches_settled) {
        if (!(full_state == next_state)) {
            full_state = next_state;
            BumpImageStateEpoch();
        }
        return;
    }

    const bool becomes_uniform =
        (span == SubresourceRange{{}, info.resources}) || (empty_before && full_state == next_state) ||
        (holder->settled && holder->settled_uniform && holder->settled_state == next_state);

    const vk::Image handle = GetImage();
    for (u32 mip = span.base.level; mip < span.base.level + span.extent.levels; ++mip) {
        const u32 layer_stop = span.base.layer + span.extent.layers;
        for (u32 layer = span.base.layer; layer < layer_stop;) {
            const u32 cell0 = mip * layer_cnt + layer;
            ASSERT(cell0 < sub_states.size());
            const State prior = sub_states[cell0];
            u32 run = 1u;
            while (layer + run < layer_stop && sub_states[cell0 + run] == prior) {
                ++run;
            }
            if (TransitionRequired(prior, dst_layout, dst_mask)) {
                EmitImageBarrier(out, handle, aspect_mask, prior, next_state, mip, 1u, layer, run);
            }
            std::fill_n(sub_states.begin() + static_cast<std::ptrdiff_t>(cell0), run, next_state);
            layer += run;
        }
    }

    if (!partial_span) {
        sub_states.clear();
    }
    holder->settled = partial_span;
    holder->settled_range = span;
    holder->settled_state = next_state;
    holder->settled_uniform = partial_span && becomes_uniform;

    const bool full_changed = !(full_state == next_state);
    full_state = next_state;
    if (full_changed || out.size() != initial_barriers) {
        BumpImageStateEpoch();
    }
}

Image::LayoutState& Image::Shadow(const State& need, bool& created) {
    auto& shadows = *tls_shadows;
    const auto [it, inserted] =
        shadows.index.try_emplace(backing, static_cast<u32>(shadows.entries.size()));
    created = inserted;
    if (inserted) {
        LayoutState state{};
        state.state = need;
        shadows.entries.push_back(LayoutShadows::Entry{this, backing, std::move(state), need});
    }
    return shadows.entries[it->second].state;
}

const Image::LayoutState& Image::Layouts() const {
    if (tls_shadows == nullptr || backing == nullptr) {
        return *backing;
    }
    auto& shadows = *tls_shadows;
    if (const auto it = shadows.index.find(backing); it != shadows.index.end()) {
        return shadows.entries[it->second].state;
    }
    State snapshot;
    {
        std::unique_lock<std::recursive_mutex> backing_lk;
        if (backing_state_locking) {
            backing_lk = std::unique_lock{backing_state_mutex};
        }
        snapshot = backing->state;
    }
    bool created = false;
    return const_cast<Image*>(this)->Shadow(snapshot, created);
}

} // namespace VideoCore

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter delegating VMA `HostImage`, recycled image pooling, and
// `ComputeImageCreateSetup` / `ComputeImageUsage` to `BineCore` via `<bine/gpu_resources_abi.h>`.
#include "textures/image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "bbport_toggles.h"
#include "common/assert.h"
#include "games/game_profile.h"
#include "render/gcn_to_vk.h"
#include "render/runtime.h"
#include "render/v2_ready.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

void EnsureImagePolicyConfigured(const BineGpuResourcesApi* api) {
    static std::once_flag once;
    std::call_once(once, [api] {
        BineGpuImagePolicyConfig pol{};
        bine_gpu_image_policy_config_init(&pol);
        if (const char* vma_mb = bb_env("BB_VMA_DEDICATED_MB")) {
            pol.vma_dedicated_bytes = std::strtoull(vma_mb, nullptr, 10) << 20;
        }
        if (const char* rec_mb = bb_env("BB_IMAGE_RECYCLE_MB"); rec_mb && *rec_mb) {
            pol.recycle_limit_bytes = std::strtoull(rec_mb, nullptr, 10) << 20;
        }
        if (const char* rec_sec = bb_env("BB_IMAGE_RECYCLE_SECONDS"); rec_sec && *rec_sec) {
            pol.recycle_max_age_seconds = std::strtoull(rec_sec, nullptr, 10);
        }
        if (const char* slow_us = bb_env("BB_SLOW_BIND_LOG")) {
            pol.slow_bind_log_us = std::strtoull(slow_us, nullptr, 10);
        }
        api->image_set_policy(&pol);
    });
}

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
    std::printf("BarrierStats (10s, %zu images):\n", entries.size());
    for (const auto& [k, e] : entries) {
        (void)k;
        std::printf("  %s: calls=%llu partial=%llu visited=%llu fills=%llu\n", e.label.c_str(),
                    static_cast<unsigned long long>(e.calls),
                    static_cast<unsigned long long>(e.partial),
                    static_cast<unsigned long long>(e.visited),
                    static_cast<unsigned long long>(e.fills));
    }
    std::fflush(stdout);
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
    if (const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
        bine_gpu_resources_api_usable(api) != 0) {
        EnsureImagePolicyConfigured(api);
        api->image_trim_recycled(keep_bytes);
    }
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
    size_bytes = std::exchange(rhs.size_bytes, 0);
    view_format_count = std::exchange(rhs.view_format_count, 0);
    image_ci = rhs.image_ci;
    view_formats = rhs.view_formats;
    recyclable = rhs.recyclable;
    api_ = rhs.api_;
    abi_handle_ = std::exchange(rhs.abi_handle_, nullptr);
    return *this;
}

void HostImage::Create(const vk::ImageCreateInfo& create_info,
                       std::span<const vk::Format> allowed_view_formats) {
    ASSERT(!image);
    api_ = RequireResourcesApi();
    EnsureImagePolicyConfigured(api_);

    image_ci = create_info;
    image_ci.pNext = nullptr;
    view_formats.fill(vk::Format::eUndefined);
    view_format_count =
        static_cast<u32>(std::min<std::size_t>(view_formats.size(), allowed_view_formats.size()));
    std::copy_n(allowed_view_formats.begin(), view_format_count, view_formats.begin());

    BineGpuHostImageConfig cfg{};
    bine_gpu_host_image_config_init(&cfg);
    cfg.explicit_device = static_cast<BineGpuVkDevice>(static_cast<VkDevice>(device));
    cfg.explicit_allocator = reinterpret_cast<BineGpuVmaAllocator>(allocator);
    cfg.flags = static_cast<uint32_t>(static_cast<VkImageCreateFlags>(image_ci.flags));
    cfg.image_type = static_cast<uint32_t>(image_ci.imageType);
    cfg.format = static_cast<uint32_t>(image_ci.format);
    cfg.width = image_ci.extent.width;
    cfg.height = image_ci.extent.height;
    cfg.depth = image_ci.extent.depth;
    cfg.mip_levels = image_ci.mipLevels;
    cfg.array_layers = image_ci.arrayLayers;
    cfg.samples = static_cast<uint32_t>(image_ci.samples);
    cfg.tiling = static_cast<uint32_t>(image_ci.tiling);
    cfg.usage = static_cast<uint32_t>(static_cast<VkImageUsageFlags>(image_ci.usage));
    cfg.initial_layout = static_cast<uint32_t>(image_ci.initialLayout);
    cfg.recyclable = recyclable ? 1u : 0u;
    cfg.view_format_count = view_format_count;
    for (u32 i = 0; i < view_format_count; ++i) {
        cfg.view_formats[i] = static_cast<uint32_t>(view_formats[i]);
    }

    BineGpuHostImageState st{};
    bine_gpu_host_image_state_init(&st);
    BbStats::VkMemTimer timer{BbStats::t_vk_alloc, BbStats::n_vk_alloc};
    const int32_t rc = api_->host_image_create(nullptr, &cfg, &abi_handle_, &st);
    ASSERT_MSG(rc == 0 && abi_handle_ != nullptr && st.vk_image != nullptr,
               "image allocation failed ({})", rc);
    image = vk::Image{static_cast<VkImage>(st.vk_image)};
    size_bytes = st.size_bytes;
    if ((st.flags & BINE_GPU_HOST_IMAGE_REUSED) == 0u) {
        BbStats::image_new_bytes.fetch_add(size_bytes, std::memory_order_relaxed);
    }
    BbStats::vk_image_bytes.fetch_add(size_bytes, std::memory_order_relaxed);
}

void HostImage::Destroy() {
    if (!image) {
        return;
    }
    BbStats::vk_image_bytes.fetch_sub(size_bytes, std::memory_order_relaxed);
    if (api_ != nullptr && abi_handle_ != nullptr) {
        BbStats::VkMemTimer timer{BbStats::t_vk_free, BbStats::n_vk_free};
        api_->host_image_destroy(abi_handle_);
        abi_handle_ = nullptr;
    }
    image = vk::Image{};
}

ImageCreateSetup ComputeImageCreateSetup(const ImageInfo& info, vk::Format resolved_format,
                                         bool feedback_loop_supported,
                                         bool is_2d_view_of_3d_supported,
                                         bool is_block_texel_view_supported, bool dcc_rt) {
    const BineGpuResourcesApi* api = RequireResourcesApi();
    BineGpuImageSetupQuery q{};
    bine_gpu_image_setup_query_init(&q);
    q.resolved_format = static_cast<uint32_t>(resolved_format);
    q.is_depth = info.props.is_depth ? 1u : 0u;
    q.is_block = info.props.is_block ? 1u : 0u;
    q.is_volume = info.props.is_volume ? 1u : 0u;
    q.dcc_rt = dcc_rt ? 1u : 0u;
    q.feedback_loop_supported = feedback_loop_supported ? 1u : 0u;
    q.view_2d_of_3d_supported = is_2d_view_of_3d_supported ? 1u : 0u;
    q.block_texel_view_supported = is_block_texel_view_supported ? 1u : 0u;

    BineGpuImageSetupResult r{};
    bine_gpu_image_setup_result_init(&r);
    const int32_t rc = api->compute_image_setup(&q, &r);
    ASSERT_MSG(rc == 0, "compute_image_setup failed ({})", rc);

    ImageCreateSetup out{};
    out.create_flags = vk::ImageCreateFlags{r.create_flags};
    out.usage_flags = vk::ImageUsageFlags{r.usage_flags};
    out.view_format_count = std::min<u32>(r.view_format_count, HostImage::MaxViewFormats);
    for (u32 i = 0; i < out.view_format_count; ++i) {
        out.view_formats[i] = static_cast<vk::Format>(r.view_formats[i]);
    }
    return out;
}

vk::ImageUsageFlags ComputeImageUsage(const ImageInfo& info, bool feedback_loop_supported,
                                      bool dcc_rt) {
    return ComputeImageCreateSetup(info, info.pixel_format, feedback_loop_supported, false, false,
                                   dcc_rt)
        .usage_flags;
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

namespace {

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

} // namespace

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
        (span == SubresourceRange{{}, info.resources}) ||
        (empty_before && full_state == next_state) ||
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

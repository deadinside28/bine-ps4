// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for
// `HostImage` and `Image`, preserving ~0 ns inline POD getters and pass-pool shadow compatibility.
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include <bine/gpu_resources_abi.h>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>

#include "common/enum.h"
#include "common/incremental_id.h"
#include "common/types.h"
#include "textures/image_content.h"
#include "textures/image_info.h"
#include "textures/image_view.h"
#include "textures/texture_replace.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Runtime;
class Instance;
} // namespace Vulkan

VK_DEFINE_HANDLE(VmaAllocator)
VK_DEFINE_HANDLE(VmaAllocation)

namespace VideoCore {

inline std::atomic<u64> image_state_epoch{0};
[[nodiscard]] inline u64 ImageStateEpoch() noexcept {
    return image_state_epoch.load(std::memory_order_relaxed);
}
inline void BumpImageStateEpoch() noexcept {
    image_state_epoch.fetch_add(1, std::memory_order_relaxed);
}

class HostImage {
public:
    HostImage() = default;
    HostImage(vk::Device bine_device, VmaAllocator bine_allocator) noexcept
        : device{bine_device}, allocator{bine_allocator} {}
    ~HostImage();
    HostImage(const HostImage&) = delete;
    HostImage& operator=(const HostImage&) = delete;
    HostImage(HostImage&& bine_other) noexcept;
    HostImage& operator=(HostImage&& bine_other) noexcept;

    static constexpr u32 MaxViewFormats = 4;

    void Create(const vk::ImageCreateInfo& bine_createInfo,
                std::span<const vk::Format> bine_viewFormats = {});
    void Destroy();
    static void TrimRecycled(vk::DeviceSize bine_keepBytes);

    std::span<const vk::Format> ViewFormats() const noexcept {
        return {view_formats.data(), view_format_count};
    }

    operator vk::Image() const noexcept {
        return image;
    }
    explicit operator bool() const noexcept {
        return bool(image);
    }

    vk::Device device{};
    VmaAllocator allocator{};
    vk::Image image{};
    vk::DeviceSize size_bytes{};
    vk::ImageCreateInfo image_ci{};
    std::array<vk::Format, MaxViewFormats> view_formats{};
    u32 view_format_count = 0;
    bool recyclable = false;

private:
    const BineGpuResourcesApi* api_{nullptr};
    BineGpuHostImageHandle abi_handle_{nullptr};
};

struct ImageCreateSetup {
    vk::ImageCreateFlags create_flags{};
    vk::ImageUsageFlags usage_flags{};
    std::array<vk::Format, HostImage::MaxViewFormats> view_formats{};
    u32 view_format_count = 0;

    std::span<const vk::Format> ViewFormats() const noexcept {
        return {view_formats.data(), view_format_count};
    }
};

ImageCreateSetup ComputeImageCreateSetup(const ImageInfo& info, vk::Format resolved_format,
                                         bool feedback_loop_supported,
                                         bool is_2d_view_of_3d_supported,
                                         bool is_block_texel_view_supported, bool dcc_rt);

vk::ImageUsageFlags ComputeImageUsage(const ImageInfo& info, bool feedback_loop_supported,
                                      bool dcc_rt);

bool IsViewFormatAllowed(const HostImage& image, vk::Format view_format);

struct Image {
    Image(const Vulkan::Instance& bine_instance, Vulkan::Runtime& bine_runtime,
          Common::SlotVector<ImageView>& bine_slotImageViews, const ImageInfo& bine_info);
    ~Image();
    Image(Image&&) = default;
    Image(const Image&) = delete;
    Image& operator=(Image&&) = default;
    Image& operator=(const Image&) = delete;

    bool Overlaps(VAddr bine_address, size_t bine_size) const noexcept {
        return info.guest_address < bine_address + bine_size &&
               bine_address < info.guest_address + info.guest_size;
    }

    struct Replacement {
        HostImage image;
        vk::Format format = vk::Format::eUndefined;
        Extent3D size{1, 1, 1};
        u32 levels = 1;
        vk::FormatFeatureFlags2 format_features{};
        vk::ImageUsageFlags usage_flags{};
        TextureReplace::Key key;
        std::shared_ptr<const TextureReplace::ReplacedTexture> texture;
        u64 generation = 0;
        u64 bytes = 0;
        vk::PipelineStageFlags2 state_stage = vk::PipelineStageFlagBits2::eAllCommands;
        vk::AccessFlags2 state_access = vk::AccessFlagBits2::eNone;
        vk::ImageLayout state_layout = vk::ImageLayout::eUndefined;
        std::vector<ImageViewInfo> view_infos;
        std::vector<ImageViewId> view_ids;
        u32 last_view = 0;
    };

    Replacement& EnsureReplacement() {
        if (!replacement) {
            replacement = std::make_unique<Replacement>();
        }
        return *replacement;
    }
    bool HasReplacement() const {
        return replacement != nullptr;
    }
    vk::Image GetImage() const {
        return replacement ? vk::Image(replacement->image) : vk::Image(backing->image);
    }
    vk::Image GetGuestImage() const {
        return vk::Image(backing->image);
    }
    vk::ImageLayout GetStateLayout() const {
        return replacement ? replacement->state_layout : Layouts().state.layout;
    }
    bool WholeInState(vk::ImageLayout bine_layout, vk::AccessFlags2 bine_access,
                      vk::PipelineStageFlags2 bine_stage) const {
        if (replacement) {
            return replacement->state_layout == bine_layout &&
                   replacement->state_access == bine_access &&
                   replacement->state_stage == bine_stage;
        }
        if (!backing) {
            return false;
        }
        const LayoutState& layouts = Layouts();
        return layouts.subresource_states.empty() && layouts.state.layout == bine_layout &&
               layouts.state.access_mask == bine_access && layouts.state.pl_stage == bine_stage;
    }
    vk::Format GetViewFormat() const {
        return replacement ? replacement->format : info.pixel_format;
    }
    vk::FormatFeatureFlags2 GetViewFormatFeatures() const {
        return replacement ? replacement->format_features : format_features;
    }
    vk::ImageUsageFlags GetViewUsage() const {
        return replacement ? replacement->usage_flags : usage_flags;
    }
    vk::DeviceSize GetHostImageSize() const {
        return replacement ? replacement->bytes : backing->image.size_bytes;
    }
    bool IsTracked() const {
        return track_addr && track_addr_end;
    }
    bool SafeToDownload() const {
        return True(Content().flags & GpuModified) && False(Content().flags & Dirty);
    }
    void AssociateDepth(ImageId bine_id, u64 bine_uid) {
        depth_id = bine_id;
        depth_uid = bine_uid;
    }
    void DisassociateDepth() {
        depth_id = {};
        depth_uid = {};
    }

    ImageView& FindView(const ImageViewInfo& bine_viewInfo, bool bine_ensureGuestSamples = true);

    using Barriers = boost::container::small_vector<vk::ImageMemoryBarrier2, 32>;
    void GetBarriers(Barriers& bine_out, vk::ImageLayout bine_dstLayout,
                     vk::AccessFlags2 bine_dstMask, vk::PipelineStageFlags2 bine_dstStage,
                     std::optional<SubresourceRange> bine_range = {});

    ImageFlagBits cache_flags = ImageFlagBits::Empty;
    ImageContentState& Content() {
        return content.Access();
    }
    const ImageContentState& Content() const {
        return content.Access();
    }
    struct Binding {
        u32 is_target : 1;
        u32 is_bound : 1;
        u32 force_general : 1;
        u32 needs_rebind : 1;
    };
    static constexpr u32 BindingLanes = 8;
    std::array<Binding, BindingLanes> bindings{};
    static inline thread_local u32 binding_lane = 0;
    [[nodiscard]] Binding& BindingState() noexcept {
        return bindings[binding_lane];
    }
    [[nodiscard]] const Binding& BindingState() const noexcept {
        return bindings[binding_lane];
    }
    ImageContent::Cell content;

    bool scene_proxy = false;
    bool MaybePromptIcon() const {
        return Content().prompt_icon == 0 && info.size.width == 32 && info.size.height == 32 &&
               info.resources.levels == 1 && info.resources.layers == 1 && info.props.is_block &&
               info.guest_size >= 1024;
    }
    VAddr track_addr = 0;
    VAddr track_addr_end = 0;
    VAddr guest_begin = 0;
    VAddr guest_end = 0;
    struct BackingImage;
    BackingImage* backing{};
    mutable u64 lru_touched_tick = ~0ull;
    u64 tick_accessed_last{};
    ImageId depth_id{};
    u64 depth_uid{};
    u64 image_uid{};

    ImageInfo info;
    ImageInfo guest_info;
    Vulkan::Runtime* runtime;
    Common::SlotVector<ImageView>* slot_image_views;
    vk::ImageAspectFlags aspect_mask = vk::ImageAspectFlagBits::eColor;
    vk::SampleCountFlags supported_samples = vk::SampleCountFlagBits::e1;
    vk::ImageUsageFlags usage_flags;
    vk::FormatFeatureFlags2 format_features;

    struct State {
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
        vk::PipelineStageFlags2 pl_stage = vk::PipelineStageFlagBits2::eAllCommands;
        vk::AccessFlags2 access_mask = vk::AccessFlagBits2::eNone;

        bool operator==(const State&) const = default;
    };
    struct LayoutState {
        State state;
        std::vector<State> subresource_states;
        SubresourceRange settled_range{};
        State settled_state{};
        bool settled = false;
        bool settled_uniform = false;
    };
    struct BackingImage : LayoutState {
        HostImage image;
        boost::container::small_vector<ImageViewInfo, 4> image_view_infos;
        boost::container::small_vector<ImageViewId, 4> image_view_ids;
        u32 last_view = 0;
        u32 num_samples;
    };
    std::deque<BackingImage> backing_images;
    struct LayoutShadows {
        struct Entry {
            Image* image;
            const BackingImage* backing;
            LayoutState state;
            State need;
        };
        std::vector<Entry> entries;
        std::unordered_map<const BackingImage*, u32> index;
        void Clear() {
            entries.clear();
            index.clear();
        }
    };
    static inline thread_local LayoutShadows* tls_shadows = nullptr;
    static inline std::recursive_mutex backing_state_mutex;
    static inline bool backing_state_locking = false;
    LayoutState& Shadow(const State& need, bool& created);
    [[nodiscard]] const LayoutState& Layouts() const;
    u64 lru_id{};
    std::unique_ptr<Replacement> replacement;
    bool suppress_replacement = false;
    ImageId self_id{};

private:
    static Common::IncrementalIdProvider<u64> next_uid;
};

} // namespace VideoCore

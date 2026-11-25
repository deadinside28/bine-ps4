// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: a guest image on the host: its Vulkan image (one per sample count it has been
// used with), its views, its layout and access state for barriers, and what the cache knows of
// it (dirty flags, the pages watched, when it was used).
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <mutex>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>

#include "common/enum.h"
#include "common/incremental_id.h"
#include "common/types.h"
#include "textures/image_info.h"
#include "textures/image_content.h"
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

/// BB_V2_PASS_IMAGE_FAST: changes whenever any image's sampled state may have: layout/access
/// (Image::GetBarriers), upload progress (resident_level), proxy/prompt/target flags, and a CPU
/// write (TextureCache::InvalidateMemory/MarkAsMaybeDirty). A memo that validated an image in a
/// render pass may skip the per-image checks while the pass and this epoch are unchanged.
inline std::atomic<u64> image_state_epoch{0};
[[nodiscard]] inline u64 ImageStateEpoch() noexcept {
    return image_state_epoch.load(std::memory_order_relaxed);
}
inline void BumpImageStateEpoch() noexcept {
    image_state_epoch.fetch_add(1, std::memory_order_relaxed);
}

/// A Vulkan image with its memory (VMA).
class HostImage {
public:
    HostImage() = default;
    HostImage(vk::Device bine_device, VmaAllocator bine_allocator) : device{bine_device}, allocator{bine_allocator} {}
    ~HostImage();
    HostImage(const HostImage&) = delete;
    HostImage& operator=(const HostImage&) = delete;
    HostImage(HostImage&& bine_other) noexcept;
    HostImage& operator=(HostImage&& bine_other) noexcept;

    static constexpr u32 MaxViewFormats = 4;

    void Create(const vk::ImageCreateInfo& bine_createInfo,
                std::span<const vk::Format> bine_viewFormats = {});
    void Destroy();
    /// Pooled images given back: all (`keep_bytes` 0) or down to `keep_bytes`.
    static void TrimRecycled(vk::DeviceSize bine_keepBytes);

    std::span<const vk::Format> ViewFormats() const noexcept {
        return {view_formats.data(), view_format_count};
    }

    operator vk::Image() const {
        return image;
    }
    explicit operator bool() const {
        return bool(image);
    }

    vk::Device device{};
    VmaAllocator allocator{};
    vk::Image image{};
    VmaAllocation allocation{};
    vk::DeviceSize size_bytes{};
    vk::ImageCreateInfo image_ci{};
    std::array<vk::Format, MaxViewFormats> view_formats{};
    u32 view_format_count = 0;
    /// The texture cache's images: a destroyed one goes to a pool of recently freed images, and a
    /// new one with the same create info takes it from there (no vkCreateImage, no allocation).
    /// The game frees and allocates the same render targets again (a menu opened: ~25 images,
    /// 106 MiB, 100-130 ms on a GTX 1050 laptop, dedicated allocations being slow on Windows).
    bool recyclable = false;
};

/// Flags, usage, and compatible view-format list for creating a VideoCore::Image backing.
struct ImageCreateSetup {
    vk::ImageCreateFlags create_flags{};
    vk::ImageUsageFlags usage_flags{};
    std::array<vk::Format, HostImage::MaxViewFormats> view_formats{};
    u32 view_format_count = 0;

    std::span<const vk::Format> ViewFormats() const noexcept {
        return {view_formats.data(), view_format_count};
    }
};

/// Computes image usage, create flags, and compatible view format list (`dcc_rt`: BB_IMAGE_DCC_RT).
ImageCreateSetup ComputeImageCreateSetup(const ImageInfo& info, vk::Format resolved_format,
                                         bool feedback_loop_supported,
                                         bool is_2d_view_of_3d_supported,
                                         bool is_block_texel_view_supported, bool dcc_rt);

/// Computes initial image usage flags for `info` (`dcc_rt`: BB_IMAGE_DCC_RT).
vk::ImageUsageFlags ComputeImageUsage(const ImageInfo& info, bool feedback_loop_supported,
                                      bool dcc_rt);

/// True if `view_format` is allowed on `image` without recreating it with unrestricted mutability.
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
        return info.guest_address < bine_address + bine_size && bine_address < info.guest_address + info.guest_size;
    }
    /// A host replacement of the guest's texture (texture_replace.h): its own image, format, size
    /// and mip count, which need not match the guest's; the guest's memory is not touched.
    struct Replacement {
        HostImage image;
        vk::Format format = vk::Format::eUndefined;
        Extent3D size{1, 1, 1};
        u32 levels = 1;
        vk::FormatFeatureFlags2 format_features{};
        vk::ImageUsageFlags usage_flags{};
        TextureReplace::Key key;
        /// The file this image was uploaded from: a reload that finds the same one has nothing to do.
        std::shared_ptr<const TextureReplace::ReplacedTexture> texture;
        u64 generation = 0;
        u64 bytes = 0;
        /// The replacement image's layout state (the guest image keeps its own in `backing`).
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
    /// The guest's own image (a dump must read it, not the replacement).
    vk::Image GetGuestImage() const {
        return vk::Image(backing->image);
    }
    /// The layout of the image the bindings sample: the replacement keeps its own state.
    vk::ImageLayout GetStateLayout() const {
        return replacement ? replacement->state_layout : Layouts().state.layout;
    }
    /// BB_TEX_STATE_FAST: the whole image (no subresource parts) already has this layout, access
    /// and stage, so a transition request would change nothing at all. Compared exactly: other
    /// access bits or a narrower recorded stage still take the transition, which widens the stage;
    /// the next write barrier must not miss reads recorded at another stage.
    bool WholeInState(vk::ImageLayout bine_layout, vk::AccessFlags2 bine_access,
                      vk::PipelineStageFlags2 bine_stage) const {
        if (replacement) {
            return replacement->state_layout == bine_layout && replacement->state_access == bine_access &&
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
    /// Written by the GPU and not changed since by anything else.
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

    /// The view with `view_info` (created on first use). `ensure_guest_samples`: switches to the
    /// backing of the guest's sample count first.
    ImageView& FindView(const ImageViewInfo& bine_viewInfo, bool bine_ensureGuestSamples = true);

    using Barriers = boost::container::small_vector<vk::ImageMemoryBarrier2, 32>;
    /// The barriers that bring `range` (else the whole image) to `dst_layout`, `dst_mask` at
    /// `dst_stage`; the state is updated as if they ran.
    void GetBarriers(Barriers& bine_out, vk::ImageLayout bine_dstLayout, vk::AccessFlags2 bine_dstMask,
                     vk::PipelineStageFlags2 bine_dstStage,
                     std::optional<SubresourceRange> bine_range = {});

    // Read by every binding of the image: together, ahead of the large ImageInfo.
    ImageFlagBits cache_flags = ImageFlagBits::Empty; // Registered/Picked only
    ImageContentState& Content() { return content.Access(); }
    const ImageContentState& Content() const { return content.Access(); }
    struct Binding {
        u32 is_target : 1;
        u32 is_bound : 1;
        u32 force_general : 1;
        u32 needs_rebind : 1;
    };
    /// The draw being recorded marks its images here; each drawing thread (stage B, the pass
    /// workers: binding_lane) has its own marks, so two passes recorded at once do not see each
    /// other's draw as theirs.
    static constexpr u32 BindingLanes = 8;
    std::array<Binding, BindingLanes> bindings{};
    static inline thread_local u32 binding_lane = 0;
    [[nodiscard]] Binding& BindingState() noexcept {
        return bindings[binding_lane];
    }
    [[nodiscard]] const Binding& BindingState() const noexcept {
        return bindings[binding_lane];
    }
    // Keep the binding marks and the hot content flags in the same first cache line. The mip
    // hashes are cold, after the upload progress/usage fields in ImageContentState.
    ImageContent::Cell content;

    bool scene_proxy = false; ///< SceneTargets holds a reduced-size proxy of it
    /// Its memory may hold one of the key guide icons (32x32, one level, block-compressed): the
    /// bytes are checked at each bind until they are one (a copy the GPU made is never uploaded).
    bool MaybePromptIcon() const {
        return Content().prompt_icon == 0 && info.size.width == 32 && info.size.height == 32 &&
               info.resources.levels == 1 && info.resources.layers == 1 && info.props.is_block &&
               info.guest_size >= 1024;
    }
    VAddr track_addr = 0;     ///< the pages watched: [track_addr, track_addr_end)
    VAddr track_addr_end = 0;
    VAddr guest_begin = 0; ///< info.guest_address
    VAddr guest_end = 0;   ///< its end
    struct BackingImage;
    BackingImage* backing{};
    mutable u64 lru_touched_tick = ~0ull; ///< the GC tick of the last LRU touch
    u64 tick_accessed_last{};
    ImageId depth_id{};
    u64 depth_uid{};
    u64 image_uid{};

    ImageInfo info;
    /// The guest's description of it (`info` without the levels texture_quality left out).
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
    /// The layout and access state of an image's backing (GetBarriers).
    struct LayoutState {
        State state;
        /// Per level and layer once parts of it were transitioned on their own.
        std::vector<State> subresource_states;
        /// The range the last per-part transition set to `settled_state` (every part in it is in
        /// that state; nothing else changes the parts): the same read-only transition again is
        /// nothing to do without walking them (a cube array of 2048 faces bound for every draw).
        SubresourceRange settled_range{};
        State settled_state{};
        bool settled = false;
        /// Every part is in `settled_state`, not only those in `settled_range`: a read of any other
        /// range in that state needs no walk either (a cube array sampled a few faces at a time by
        /// ~230 draws a frame, 48 parts walked each).
        bool settled_uniform = false;
    };
    struct BackingImage : LayoutState {
        HostImage image;
        boost::container::small_vector<ImageViewInfo, 4> image_view_infos;
        boost::container::small_vector<ImageViewId, 4> image_view_ids;
        u32 last_view = 0; ///< index of the view FindView returned last
        u32 num_samples;
    };
    std::deque<BackingImage> backing_images;
    /// bbport pass pool (docs/PASS_POOL.ru.md): the layout states a pass worker's pass sees. An
    /// image's first use in the pass assumes it arrives in `need` (the stitcher transitions it
    /// there before the pass, in the segments' order) and is tracked from there; the pass's last
    /// states become the image's own once the pass is stitched.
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
    /// Pass pool with workers: the backings' own layout states are written by the sequencer's
    /// barriers and by the stitcher on a worker (Stitch) at the same time. Both take this lock
    /// (short, nothing waits under it); off without workers.
    static inline std::recursive_mutex backing_state_mutex;
    static inline bool backing_state_locking = false;
    /// The pass's shadow of this image's backing (`created`: made now, assuming `need`).
    LayoutState& Shadow(const State& need, bool& created);
    /// The layout state this thread sees: its pass's shadow (made from the backing's whole state
    /// on first use) or the backing's own.
    [[nodiscard]] const LayoutState& Layouts() const;
    u64 lru_id{};
    /// The host replacement of this image, once a mod file matched its key (GetImage, views and
    /// barriers then use it).
    std::unique_ptr<Replacement> replacement;
    /// The cache is re-uploading the guest copy before it copies or retargets the image: a fresh
    /// replacement would make the copy sizes and the target usage disagree with the guest's.
    bool suppress_replacement = false;
    ImageId self_id{};

private:
    static Common::IncrementalIdProvider<u64> next_uid;
};

} // namespace VideoCore

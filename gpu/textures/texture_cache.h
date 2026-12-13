// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine textures: resident guest image cache, subresource resolution, page watch, and LRU eviction.
#pragma once

#include "textures/sampler.h"
#include "textures/range_generations.h"
#include "textures/image_view.h"
#include "textures/image_registry.h"
#include "textures/image.h"
#include "textures/detiler.h"
#include "shader/resource.h"
#include "common/slot_vector.h"
#include "common/lru_cache.h"
#include "bbport_toggles.h"

#include <tsl/robin_map.h>
#include <boost/container/small_vector.hpp>

#include <unordered_set>
#include <tuple>
#include <string>
#include <optional>
#include <mutex>
#include <chrono>
#include <atomic>
#include <array>

namespace BbCp {
class CommandProcessor;
}
namespace BbMem {
class PageWatch;
}
namespace BbVideoOut {
struct BufferAttributeGroup;
}
namespace Vulkan {
class Instance;
class Scheduler;
class Runtime;
class PassRunner;
} // namespace Vulkan

namespace VideoCore {

class BufferCache;

void ReportPartialUploads();

class TextureCache {
public:
    enum class BindingType : u32 {
        Texture,
        RenderTarget,
        Storage,
        VideoOut,
        DepthTarget,
    };

    enum class MetaType {
        CMask,
        FMask,
        HTile,
    };

    struct ImageDesc {
        ImageInfo info{};
        ImageViewInfo view_info{};
        BindingType type{BindingType::Texture};

        ImageDesc() = default;
        ImageDesc(const Gcn::Image& gcn_img, const Shader::ImageResource& res)
            : info{gcn_img, res},
              view_info{gcn_img, res},
              type{res.is_written ? BindingType::Storage : BindingType::Texture} {}
        ImageDesc(const Gcn::DepthBuffer& db, Gcn::DepthView view, Gcn::DepthControl ctrl,
                  VAddr htile_addr, Gcn::CbDbExtent hint, bool write_buf = false)
            : info{db, view.NumSlices(), htile_addr, hint, write_buf},
              view_info{db, view, ctrl},
              type{BindingType::DepthTarget} {}
        ImageDesc(const Gcn::ColorBuffer& cb, Gcn::CbDbExtent hint)
            : info{cb, hint}, view_info{cb}, type{BindingType::RenderTarget} {}
        ImageDesc(const BbVideoOut::BufferAttributeGroup& vo, VAddr cpu_addr)
            : info{vo, cpu_addr}, type{BindingType::VideoOut} {}
    };

    struct ViewMemo {
        ImageViewId view_id{};
        ImageId image_id{};
        const void* backing = nullptr;
    };

    TextureCache(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler,
                 Vulkan::Runtime& runtime, BbCp::CommandProcessor* command_processor,
                 BufferCache& buffer_cache, BbMem::PageWatch& page_watch);
    ~TextureCache();

    [[nodiscard]] vk::Sampler GetSampler(const Gcn::Sampler& sampler,
                                         Gcn::BorderColorBuffer border_color_base, bool is_depth,
                                         float extra_lod_bias = 0.0f);
    [[nodiscard]] ImageId FindImageFromRange(VAddr address, size_t size, bool ensure_valid = true);
    [[nodiscard]] ImageView& FindDepthTarget(ImageId image_id, const ImageDesc& desc);
    [[nodiscard]] ImageId FindImageLayer(VAddr address, size_t size, u32& layer);
    [[nodiscard]] ImageView& FindTexture(ImageId image_id, const ImageDesc& desc,
                                         ViewMemo* memo = nullptr, bool refresh = true);

    [[nodiscard]] u64 SamplerEpoch() const noexcept {
        return sampler_epoch.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 RegistryGeneration() const noexcept {
        return registry_generation.load(std::memory_order_acquire);
    }

    [[nodiscard]] vk::ImageView CubeDummyView() const { return cube_dummy_view.get(); }
    [[nodiscard]] ImageView& FindRenderTarget(ImageId image_id, const ImageDesc& desc);
    [[nodiscard]] ImageId FindImage(ImageDesc& desc, bool exact_fmt = false);
    [[nodiscard]] u64 WideRangeGeneration() const noexcept {
        return range_generations.Wide();
    }
    [[nodiscard]] u64 RangeGeneration(VAddr address, u64 size) const noexcept {
        return range_generations.Of(address, size);
    }
    [[nodiscard]] bool HoldsRangeGeneration(u64 generation, VAddr address,
                                            u64 size) const noexcept {
        return range_generations.Holds(generation, address, size);
    }

    [[nodiscard]] ImageView& GetImageView(ImageViewId id) {
        return slot_image_views[id];
    }
    [[nodiscard]] Image* TryGetImage(ImageId id, u64 uid) {
        if (!slot_images.is_allocated(id)) {
            return nullptr;
        }
        Image& candidate = slot_images[id];
        if (uid != 0 && candidate.image_uid != uid) {
            return nullptr;
        }
        return &candidate;
    }
    [[nodiscard]] Image& GetImage(ImageId id) {
        Image& found = slot_images[id];
        TouchImage(found);
        return found;
    }
    void MarkFound(ImageId image_id) {
        slot_images[image_id].tick_accessed_last = CurrentTick();
    }
    ImageId GetAssociatedDepth(Image& image);

    [[nodiscard]] bool HasDefinedContents(ImageId image_id) const noexcept;
    void SetDefinedContents(ImageId image_id, bool has_defined_contents) noexcept;
    void InvalidateDefinedContentsRange(VAddr addr, size_t size);

    [[nodiscard]] bool IsUpToDate(ImageId image_id) const {
        return IsUpToDate(slot_images[image_id]);
    }
    void UpdateImage(ImageId image_id, bool partial_ok = false) {
        if (IsUpToDate(slot_images[image_id]) &&
            !BbToggle::Disabled(BbToggle::UpdateImageFastPath)) {
            return;
        }
        std::scoped_lock guard{mutex};
        Image& img = slot_images[image_id];
        const vk::ImageLayout layout_before = img.GetStateLayout();
        const u8 res_before = img.Content().resident_level;
        const bool was_dirty = True(img.Content().flags & ImageFlagBits::Dirty);
        TrackImage(image_id);
        TouchImage(img);
        WatchImage(img, "update image (slow path)");
        RefreshImage(img, partial_ok);
        if (img.HasReplacement() || img.GetStateLayout() != layout_before ||
            img.Content().resident_level < res_before ||
            (was_dirty && img.GetStateLayout() != vk::ImageLayout::eUndefined)) {
            SetDefinedContents(image_id, true);
        }
    }
    void WatchImage(const Image& image, const char* what);
    void RefreshImage(Image& image, bool partial_ok = false);

    void ProcessDownloadImages();
    void PumpPartialUploads();
    u64 FreeDeadImages(VAddr addr, size_t size, u64* gpu_made_bytes = nullptr);
    void UnmapMemory(VAddr cpu_addr, size_t size);
    void InvalidateMemoryFromGPU(VAddr address, size_t max_size);
    void InvalidateMemory(VAddr addr, size_t size);
    [[nodiscard]] bool DownloadsQueued() const noexcept {
        return downloads_queued.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::optional<MetaType> IsMeta(VAddr address) const {
        const auto pos = surface_metas.find(address);
        if (pos == surface_metas.end()) {
            return std::nullopt;
        }
        return pos->second.type;
    }
    [[nodiscard]] bool IsMetaCleared(VAddr address, u32 slice) const {
        const auto pos = surface_metas.find(address);
        return pos != surface_metas.end() && ((pos->second.clear_mask & (1u << slice)) != 0u);
    }
    bool ClearMeta(VAddr address) {
        const auto pos = surface_metas.find(address);
        if (pos == surface_metas.end()) {
            return false;
        }
        pos.value().clear_mask = -1;
        return true;
    }
    bool TouchMeta(VAddr address, u32 slice, bool is_clear) {
        const auto pos = surface_metas.find(address);
        if (pos == surface_metas.end()) {
            return false;
        }
        const s32 slice_mask = static_cast<s32>(1u << slice);
        pos.value().clear_mask =
            is_clear ? (pos.value().clear_mask | slice_mask) : (pos.value().clear_mask & ~slice_mask);
        return true;
    }

    void RunGarbageCollector();
    static void NoteVramShort();

    Detiler& GetTileManager() noexcept {
        return detiler;
    }
    std::string DescribeImagesIn(VAddr addr, u64 size);

    void ClearMetaFlags(Image& img) noexcept {
        img.cache_flags &= ~ImageFlagBits::Picked;
    }

    template <typename Func>
    void ForEachImageInRegionLocked(VAddr addr, size_t size, Func&& func) {
        std::scoped_lock lk{mutex};
        ForEachImageInRegion(addr, size, std::forward<Func>(func));
    }

    template <typename Func>
    void ForEachImageInRegion(VAddr addr, size_t size, Func&& func) {
        using ResultT = std::invoke_result_t<Func, ImageId, Image&>;
        boost::container::small_vector<ImageId, 16> seen;
        const auto visit_page = [&](const ImageRegistry::Ids& ids) -> bool {
            for (const ImageId img_id : ids) {
                Image& entry = slot_images[img_id];
                if (!entry.Overlaps(addr, size) || True(entry.cache_flags & ImageFlagBits::Picked)) {
                    continue;
                }
                entry.cache_flags |= ImageFlagBits::Picked;
                seen.push_back(img_id);
                if constexpr (std::is_same_v<ResultT, bool>) {
                    if (func(img_id, entry)) {
                        return true;
                    }
                } else {
                    func(img_id, entry);
                }
            }
            return false;
        };
        registry.ForEachPage(addr, size, visit_page);
        for (const ImageId img_id : seen) {
            ClearMetaFlags(slot_images[img_id]);
        }
    }

private:
    friend class Vulkan::PassRunner;
    friend class BufferCache;
    using ImageIds = boost::container::small_vector<ImageId, 16>;

    [[nodiscard]] bool IsUpToDate(const Image& img) const noexcept {
        const u32 content_flags = __atomic_load_n(
            reinterpret_cast<const u32*>(&img.Content().flags), __ATOMIC_ACQUIRE);
        const u32 reg_flags =
            __atomic_load_n(reinterpret_cast<const u32*>(&img.cache_flags), __ATOMIC_ACQUIRE);
        return (content_flags & static_cast<u32>(ImageFlagBits::Dirty)) == 0u &&
               (reg_flags & static_cast<u32>(ImageFlagBits::Registered)) != 0u &&
               img.Content().resident_level == 0u && img.track_addr == img.guest_begin &&
               img.track_addr_end == img.guest_end && img.lru_touched_tick == gc_tick;
    }
    u64 CurrentTick() const;

    std::tuple<ImageId, int, int> ResolveOverlap(const ImageInfo& info, BindingType binding,
                                                 ImageId cache_id, ImageId merged_id);
    ImageId ResolveDepthOverlap(const ImageInfo& info, BindingType binding, ImageId cache_id);
    ImageId ExpandImage(const ImageInfo& info, ImageId image_id);
    ImageId InsertImage(const ImageInfo& info);
    void QueueDownload(ImageId image_id);

    void DeleteImage(ImageId image_id, bool idle_gc = false);
    void TouchImage(const Image& image);
    void MarkAsMaybeDirty(ImageId image_id, Image& image);
    void UntrackImageTail(ImageId image_id);
    void UntrackImageHead(ImageId image_id);
    void UntrackImage(ImageId image_id);
    void TrackImageTail(ImageId image_id);
    void TrackImageHead(ImageId image_id);
    void TrackImage(ImageId image_id);
    void UnregisterImage(ImageId image_id);
    void RegisterImage(ImageId image_id);

    void PublishTargetViewForImage(const Image& image, const ImageDesc& desc,
                                   const ImageView& view, bool is_depth) noexcept;
    void InvalidateTargetViewForImage(const Image& image) noexcept;

    void FreeImage(ImageId image_id, bool idle_gc = false) {
        InvalidateTargetViewForImage(slot_images[image_id]);
        UntrackImage(image_id);
        UnregisterImage(image_id);
        DeleteImage(image_id, idle_gc);
    }

    static void AdjustView(const Image& image, ImageViewInfo& view);
    u32 SkipLevelsFor(const ImageDesc& desc);
    u32 PartialUploadStart(const Image& image);
    void UploadRemainingLevels(Image& image, bool partial_ok);
    void UploadImageLevels(Image& image, u32 first_level, std::span<vk::BufferImageCopy> copies);
    void UploadReplacementLevels(Image& image, const TextureReplace::ReplacedTexture& texture);
    void DropTextureReplacement(Image& image, const char* why);
    void ReloadTextureReplacement(Image& image);
    void ApplyTextureReplacement(Image& image, const TextureReplace::Key& key);
    void MaybeTextureReplacement(Image& image);
    std::unordered_set<VAddr> whole_textures;

    void GarbageCollectSamplers();
    void GarbageCollectImages();
    void UpdateMemoryBudget(u64 budget = 0);
    bool KeepsGpuData(const Image& image, bool compare);
    void DownloadImageMemory(ImageId image_id, bool sync);

    struct MetaInfo {
        MetaType type;
        s32 clear_mask = -1;
        u64 image_uid = 0;
    };

    void RegisterTargetMeta(VAddr address, MetaType type, u64 image_uid, s32 clear_mask = -1);
    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::Runtime& runtime;
    BufferCache& buffer_cache;
    BbMem::PageWatch& page_watch;
    BbCp::CommandProcessor* command_processor;
    Detiler detiler;
    const bool readback_linear_images;

    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageView> slot_image_views;
    HostImage cube_dummy_image;
    vk::UniqueImageView cube_dummy_view;
    ImageRegistry registry;
    RangeGenerations range_generations;
    std::recursive_mutex mutex;
    std::atomic<u64> registry_generation{0};

    void NoteImagesChanged(const Image& image) {
        range_generations.Bump(image.info.guest_address, image.info.guest_size);
        ++registry_generation;
    }

    struct FoundImage {
        VAddr address = 0;
        u64 size = 0;
        Extent3D extent{};
        vk::Format format{};
        Gcn::ImageType type{};
        bool exact_fmt = false;
        BindingType binding{};
        u32 levels = 0;
        u32 layers = 0;
        u64 generation = ~0ull;
        ImageId image_id{};
        int view_mip = -1;
        int view_slice = -1;
    };
    std::array<FoundImage, 1024> found_images{};

    std::mutex samplers_mutex;
    tsl::robin_map<u64, Sampler> samplers;
    Common::LeastRecentlyUsedCache<u64, u64> sampler_lru;
    std::atomic<u64> sampler_epoch{0};
    u64 trigger_gc_samplers = 0;
    u64 pressure_gc_samplers = 0;
    u64 critical_gc_samplers = 0;

    std::mutex download_mutex;
    std::unordered_set<ImageId> download_images;
    std::atomic<bool> downloads_queued{false};

    Common::LeastRecentlyUsedCache<ImageId, u64> lru_cache;
    std::array<u64, 64> gc_tick_at_second{};
    std::chrono::steady_clock::time_point gc_report_time{};
    static inline std::atomic<u64> vram_short_until{0};
    u64 gc_tick = 0;
    u64 gc_second = 0;
    u64 gc_evictions = 0;
    u64 gc_downloads = 0;
    u64 total_used_memory = 0;
    u64 trigger_gc_memory = 0;
    u64 pressure_gc_memory = 0;
    u64 critical_gc_memory = 0;

    tsl::robin_map<VAddr, MetaInfo> surface_metas;

    struct ImageDefinedState {
        u64 image_uid = 0;
        bool has_defined_contents = false;
    };
    std::vector<ImageDefinedState> image_defined_states_;
    void EnqueuePartialUploadLocked(ImageId image_id);
    std::vector<ImageId> partial_upload_ids_;
    std::atomic<bool> has_partial_uploads_{false};
};

} // namespace VideoCore

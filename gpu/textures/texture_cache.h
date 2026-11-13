// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: the cache of guest images on the host. Images are found by address and
// description (FindImage: an exact match, else one resolved from the overlapping images: a
// subresource view, an expanded or recreated image, or a new one), kept up to date with guest
// memory (their pages are watched; a write marks them dirty, the next use uploads them, detiled
// on the GPU), written back where the guest reads what the GPU rendered, and evicted when VRAM
// runs short (least recently used first).
//
// One mutex guards the registry; the fast paths every binding takes (UpdateImage of a clean image,
// a remembered FindImage result) avoid it.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>

#include <boost/container/small_vector.hpp>
#include <tsl/robin_map.h>

#include "bbport_toggles.h"
#include "textures/range_generations.h"
#include "common/lru_cache.h"
#include "common/slot_vector.h"
#include "shader/resource.h"
#include "textures/detiler.h"
#include "textures/image.h"
#include "textures/image_registry.h"
#include "textures/image_view.h"
#include "textures/sampler.h"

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
} // namespace Vulkan

namespace Vulkan {
class PassRunner;
}

namespace VideoCore {

class BufferCache;

/// Texture uploads lines (partial uploads under the frame's budget), at most every 10 s.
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

    /// What a binding asks for: the image and the view of it.
    struct ImageDesc {
        ImageInfo info;
        BindingType type{BindingType::Texture};
        ImageViewInfo view_info;

        ImageDesc() = default;
        ImageDesc(const Gcn::Image& bine_image, const Shader::ImageResource& bine_desc)
            : info{bine_image, bine_desc},
              type{bine_desc.is_written ? BindingType::Storage : BindingType::Texture},
              view_info{bine_image, bine_desc} {}
        ImageDesc(const Gcn::ColorBuffer& bine_buffer, Gcn::CbDbExtent bine_hint)
            : info{bine_buffer, bine_hint}, type{BindingType::RenderTarget}, view_info{bine_buffer} {}
        ImageDesc(const Gcn::DepthBuffer& bine_buffer, Gcn::DepthView bine_view, Gcn::DepthControl bine_control,
                  VAddr bine_htileAddress, Gcn::CbDbExtent bine_hint, bool bine_writeBuffer = false)
            : info{bine_buffer, bine_view.NumSlices(), bine_htileAddress, bine_hint, bine_writeBuffer},
              type{BindingType::DepthTarget}, view_info{bine_buffer, bine_view, bine_control} {}
        ImageDesc(const BbVideoOut::BufferAttributeGroup& bine_group, VAddr bine_cpuAddress)
            : info{bine_group, bine_cpuAddress}, type{BindingType::VideoOut} {}
    };

    /// A FindTexture result remembered by the caller, for the same image and view.
    struct ViewMemo {
        ImageId image_id{};
        const void* backing = nullptr;
        ImageViewId view_id{};
    };

    enum class MetaType {
        CMask,
        FMask,
        HTile,
    };

    TextureCache(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                 Vulkan::Runtime& bine_runtime, BbCp::CommandProcessor* bine_commandProcessor,
                 BufferCache& bine_bufferCache, BbMem::PageWatch& bine_pageWatch);
    ~TextureCache();

    // Lookup.

    /// The image the description asks for (found, resolved from overlaps, or created); a view
    /// into a larger image puts its level and layer into `desc.view_info`. `exact_fmt`: only an
    /// image of the very format.
    [[nodiscard]] ImageId FindImage(ImageDesc& bine_desc, bool bine_exactFmt = false);
    /// The image starting at `address` (`ensure_valid`: written by the GPU and clean).
    [[nodiscard]] ImageId FindImageFromRange(VAddr bine_address, size_t bine_size, bool bine_ensureValid = true);
    /// The single-level array (or cube) image one of whose layers is exactly
    /// [address, address + size), and that layer.
    [[nodiscard]] ImageId FindImageLayer(VAddr bine_address, size_t bine_size, u32& bine_layer);
    /// The view a texture or storage binding uses; `refresh` false: an image found out of date is
    /// used as is (the caller checked it).
    [[nodiscard]] ImageView& FindTexture(ImageId bine_imageId, const ImageDesc& bine_desc,
                                         ViewMemo* bine_memo = nullptr, bool bine_refresh = true);
    [[nodiscard]] ImageView& FindRenderTarget(ImageId bine_imageId, const ImageDesc& bine_desc);
    [[nodiscard]] ImageView& FindDepthTarget(ImageId bine_imageId, const ImageDesc& bine_desc);
    /// The sampler of an S#.
    [[nodiscard]] vk::Sampler GetSampler(const Gcn::Sampler& bine_sampler,
                                         Gcn::BorderColorBuffer bine_borderColorBase, bool bine_isDepth,
                                         float bine_extraLodBias = 0.0f);
    /// Counts sampler evictions (GarbageCollectSamplers): a handle read at another epoch is dead.
    [[nodiscard]] u64 SamplerEpoch() const {
        return sampler_epoch.load(std::memory_order_acquire);
    }

    Image* TryGetImage(ImageId bine_id, u64 bine_uid) {
        if (!slot_images.is_allocated(bine_id)) {
            return nullptr;
        }
        Image& bine_image = slot_images[bine_id];
        return !bine_uid || bine_image.image_uid == bine_uid ? &bine_image : nullptr;
    }
    [[nodiscard]] Image& GetImage(ImageId bine_id) {
        Image& bine_image = slot_images[bine_id];
        TouchImage(bine_image);
        return bine_image;
    }
    [[nodiscard]] ImageView& GetImageView(ImageViewId bine_id) {
        return slot_image_views[bine_id];
    }
    /// The depth image a stencil image belongs to, while it still lives.
    ImageId GetAssociatedDepth(Image& bine_image);

    /// Changes whenever an image is registered or unregistered.
    [[nodiscard]] u64 RegistryGeneration() const noexcept {
        return registry_generation.load(std::memory_order_acquire);
    }
    /// Changes whenever any image range generation is bumped (O(1) fast check before RangeGeneration).
    [[nodiscard]] u64 WideRangeGeneration() const noexcept {
        return range_generations.Wide();
    }
    /// Changes whenever an image over [address, address + size) is (un)registered or its views
    /// change (RangeGenerations): the validity of a memoized lookup of a T# there.
    [[nodiscard]] u64 RangeGeneration(VAddr bine_address, u64 bine_size) const noexcept {
        return range_generations.Of(bine_address, bine_size);
    }
    /// Whether a memoized found_generation (a RangeGeneration, never the registry-wide counter)
    /// still holds for the image's memory.
    [[nodiscard]] bool HoldsRangeGeneration(u64 bine_generation, VAddr bine_address,
                                            u64 bine_size) const noexcept {
        return range_generations.Holds(bine_generation, bine_address, bine_size);
    }
    /// A memoized lookup found the image: its access tick (FindImage's), the LRU touch comes
    /// with UpdateImage.
    void MarkFound(ImageId bine_imageId) {
        slot_images[bine_imageId].tick_accessed_last = CurrentTick();
    }

    // Keeping images up to date.

    /// Whether UpdateImage has nothing to do: clean, registered, watched whole, touched this
    /// collection period.
    [[nodiscard]] bool IsUpToDate(ImageId bine_imageId) const {
        return IsUpToDate(slot_images[bine_imageId]);
    }
    /// Uploads what the guest changed; every binding comes here (lock-free when clean).
    /// `partial_ok`: a sampled view of all its levels binds it, so a new upload may start with its
    /// small levels within the frame's budget (RefreshImage).
    void UpdateImage(ImageId bine_imageId, bool bine_partialOk = false) {
        if (!BbToggle::Disabled(BbToggle::UpdateImageFastPath) &&
            IsUpToDate(slot_images[bine_imageId])) {
            return;
        }
        std::scoped_lock bine_lock{mutex};
        Image& bine_image = slot_images[bine_imageId];
        TrackImage(bine_imageId);
        WatchImage(bine_image, "update image (slow path)");
        TouchImage(bine_image);
        RefreshImage(bine_image, bine_partialOk);
    }
    /// Uploads the image if it is dirty (detiled on the GPU), or more of the levels a partial
    /// upload left out (Image::resident_level) as the frame's budget allows.
    void RefreshImage(Image& bine_image, bool bine_partialOk = false);
    /// BB_IMAGE_WATCH=addr (diagnostics): what happens to the image at that address.
    void WatchImage(const Image& bine_image, const char* bine_what);

    // Guest memory events.

    /// The guest wrote [addr, addr + size): the images there are dirty (or maybe dirty).
    void InvalidateMemory(VAddr bine_addr, size_t bine_size);
    /// The GPU wrote the memory of the image starting at `address` as a buffer.
    /// GPU buffer write: refresh images starting here and wholly covered by max_size.
    void InvalidateMemoryFromGPU(VAddr bine_address, size_t bine_maxSize);
    /// The range was unmapped: its images go.
    void UnmapMemory(VAddr bine_cpuAddr, size_t bine_size);
    /// bbport: the game's allocator freed the range: images wholly inside it go now (not after
    /// the collector's idle time). The number of bytes of images freed.
    /// `gpu_made_bytes`: adds the bytes of those the GPU had written as images.
    u64 FreeDeadImages(VAddr bine_addr, size_t bine_size, u64* bine_gpuMadeBytes = nullptr);
    /// Writes back the images queued for it (BB_READBACK_LINEAR).
    void ProcessDownloadImages();
    /// Write-backs are queued (ProcessDownloadImages would wait for the GPU).
    [[nodiscard]] bool DownloadsQueued() const noexcept {
        return downloads_queued.load(std::memory_order_acquire);
    }

    // Surface metadata (CMASK, FMASK, HTILE) of bound targets.

    std::optional<MetaType> IsMeta(VAddr bine_address) const {
        const auto bine_it = surface_metas.find(bine_address);
        return bine_it != surface_metas.end() ? std::optional{bine_it->second.type} : std::nullopt;
    }
    bool IsMetaCleared(VAddr bine_address, u32 bine_slice) const {
        const auto bine_it = surface_metas.find(bine_address);
        return bine_it != surface_metas.end() && (bine_it->second.clear_mask & (1u << bine_slice));
    }
    bool ClearMeta(VAddr bine_address) {
        const auto bine_it = surface_metas.find(bine_address);
        if (bine_it == surface_metas.end()) {
            return false;
        }
        bine_it.value().clear_mask = -1;
        return true;
    }
    bool TouchMeta(VAddr bine_address, u32 bine_slice, bool bine_isClear) {
        const auto bine_it = surface_metas.find(bine_address);
        if (bine_it == surface_metas.end()) {
            return false;
        }
        if (bine_isClear) {
            bine_it.value().clear_mask |= 1u << bine_slice;
        } else {
            bine_it.value().clear_mask &= ~(1u << bine_slice);
        }
        return true;
    }

    // Memory.

    /// Once per guest submission: evicts unused images and samplers when memory runs short.
    void RunGarbageCollector();
    /// VRAM ran out (any thread): for the next 30 s the collector evicts by submissions again
    /// instead of keeping textures unused for seconds.
    static void NoteVramShort();
    static bool VramShort();

    Detiler& GetTileManager() noexcept {
        return detiler;
    }
    /// Diagnostics: the images over [addr, addr + size), briefly.
    std::string DescribeImagesIn(VAddr bine_addr, u64 bine_size);

    /// Calls `func(id, image)` once for each image overlapping [addr, addr + size); a `func`
    /// returning bool stops at true.
    /// ForEachImageInRegion under the registry mutex (diagnostics from other threads).
    template <typename Func>
    void ForEachImageInRegionLocked(VAddr bine_addr, size_t bine_size, Func&& bine_func) {
        std::scoped_lock bine_lock{mutex};
        ForEachImageInRegion(bine_addr, bine_size, std::forward<Func>(bine_func));
    }

    template <typename Func>
    void ForEachImageInRegion(VAddr bine_addr, size_t bine_size, Func&& bine_func) {
        using Result = std::invoke_result_t<Func, ImageId, Image&>;
        boost::container::small_vector<ImageId, 16> bine_seen;
        registry.ForEachPage(bine_addr, bine_size, [&](const ImageRegistry::Ids& bine_ids) {
            for (const ImageId bine_id : bine_ids) {
                Image& bine_image = slot_images[bine_id];
                if (True(bine_image.cache_flags & ImageFlagBits::Picked) || !bine_image.Overlaps(bine_addr, bine_size)) {
                    continue;
                }
                bine_image.cache_flags |= ImageFlagBits::Picked;
                bine_seen.push_back(bine_id);
                if constexpr (std::is_same_v<Result, bool>) {
                    if (bine_func(bine_id, bine_image)) {
                        return true;
                    }
                } else {
                    bine_func(bine_id, bine_image);
                }
            }
            return false;
        });
        for (const ImageId bine_id : bine_seen) {
            slot_images[bine_id].cache_flags &= ~ImageFlagBits::Picked;
        }
    }

private:
    friend class Vulkan::PassRunner; // diagnostics: the owners of the cache locks (BB_EXP_DUMP_WORKERS_AT)
    friend class BufferCache;        // ObtainBuffer under the same lock while pass workers run
    using ImageIds = boost::container::small_vector<ImageId, 16>;

    bool IsUpToDate(const Image& bine_image) const {
        // The flags are read atomically: a racing invalidation races the same way with the
        // locked path.
        const u32 bine_flags = __atomic_load_n(
            reinterpret_cast<const u32*>(&bine_image.Content().flags), __ATOMIC_ACQUIRE);
        const u32 bine_cached = __atomic_load_n(
            reinterpret_cast<const u32*>(&bine_image.cache_flags), __ATOMIC_ACQUIRE);
        return (bine_flags & u32(ImageFlagBits::Dirty)) == 0 &&
               (bine_cached & u32(ImageFlagBits::Registered)) != 0 &&
               bine_image.Content().resident_level == 0 &&
               bine_image.track_addr == bine_image.guest_begin && bine_image.track_addr_end == bine_image.guest_end &&
               bine_image.lru_touched_tick == gc_tick;
    }
    u64 CurrentTick() const;

    // Lookup (texture_cache.cpp).
    ImageId InsertImage(const ImageInfo& bine_info);
    std::tuple<ImageId, int, int> ResolveOverlap(const ImageInfo& bine_info, BindingType bine_binding,
                                                 ImageId bine_cacheId, ImageId bine_mergedId);
    ImageId ResolveDepthOverlap(const ImageInfo& bine_info, BindingType bine_binding, ImageId bine_cacheId);
    ImageId ExpandImage(const ImageInfo& bine_info, ImageId bine_imageId);
    void QueueDownload(ImageId bine_imageId);

    // Registry and page watching (texture_cache_track.cpp).
    void RegisterImage(ImageId bine_imageId);
    void UnregisterImage(ImageId bine_imageId);
    void TrackImage(ImageId bine_imageId);
    void TrackImageHead(ImageId bine_imageId);
    void TrackImageTail(ImageId bine_imageId);
    void UntrackImage(ImageId bine_imageId);
    void UntrackImageHead(ImageId bine_imageId);
    void UntrackImageTail(ImageId bine_imageId);
    void MarkAsMaybeDirty(ImageId bine_imageId, Image& bine_image);
    void TouchImage(const Image& bine_image);
    void DeleteImage(ImageId bine_imageId);
    /// texture_quality: the guest levels a new texture of `desc` leaves out (0, 1 or 2).
    u32 SkipLevelsFor(const ImageDesc& bine_desc);
    /// A view of a texture without its largest levels: the guest's levels made the image's.
    static void AdjustView(const Image& bine_image, ImageViewInfo& bine_view);
    /// The texture upload budget (BB_TEXTURE_UPLOAD_MB_PER_FRAME): the image level a new upload
    /// of `image` starts at, its larger levels left for later frames (0: all of it now).
    u32 PartialUploadStart(const Image& bine_image);
    /// More of the levels a partial upload left out, as the frame's budget allows (all of them
    /// unless `partial_ok`: a binding that cannot clamp its view to the levels there).
    void UploadRemainingLevels(Image& bine_image, bool bine_partialOk);
    /// RefreshImage's upload: `copies` of levels from `first_level` on, detiled from there.
    void UploadImageLevels(Image& bine_image, u32 bine_firstLevel, std::span<vk::BufferImageCopy> bine_copies);
    /// Texture replacement (texture_cache_replace.cpp): hash the guest's level 0 after a full
    /// upload, dump it once, and install/refresh the host image a mod provides.
    void MaybeTextureReplacement(Image& bine_image);
    void ApplyTextureReplacement(Image& bine_image, const TextureReplace::Key& bine_key);
    void ReloadTextureReplacement(Image& bine_image);
    /// Gives up the host image (a target/storage bind or a guest-to-guest copy): the guest copy is
    /// uploaded again before the next use.
    void DropTextureReplacement(Image& bine_image, const char* bine_why);
    /// Uploads all levels of `texture` into the image's replacement host image.
    void UploadReplacementLevels(Image& bine_image, const TextureReplace::ReplacedTexture& bine_texture);
    /// Addresses whose textures stay whole (bound otherwise than sampled, or viewed in part).
    std::unordered_set<VAddr> whole_textures;

    void FreeImage(ImageId bine_imageId) {
        UntrackImage(bine_imageId);
        UnregisterImage(bine_imageId);
        DeleteImage(bine_imageId);
    }

    // Memory (texture_cache_memory.cpp).
    void DownloadImageMemory(ImageId bine_imageId, bool bine_sync);
    /// The collector: whether the image holds GPU data its memory lacks (written back first).
    /// `compare`: a maybe CPU-written one is checked against its bytes (else counted as such).
    bool KeepsGpuData(const Image& bine_image, bool bine_compare);
    void GarbageCollectImages();
    void GarbageCollectSamplers();
    /// The collector's marks from `budget` (0: the startup budget).
    void UpdateMemoryBudget(u64 bine_budget = 0);

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::Runtime& runtime;
    BbCp::CommandProcessor* command_processor;
    BufferCache& buffer_cache;
    BbMem::PageWatch& page_watch;
    Detiler detiler;
    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageView> slot_image_views;
    ImageRegistry registry;
    std::recursive_mutex mutex; ///< recursive: pass workers take it on the draw path's entry points too
    std::atomic<u64> registry_generation{0};
    RangeGenerations range_generations;
    /// The images over this one's memory changed: both generations move.
    void NoteImagesChanged(const Image& bine_image) {
        ++registry_generation;
        range_generations.Bump(bine_image.info.guest_address, bine_image.info.guest_size);
    }
    const bool readback_linear_images;

    /// FindImage results while the registry is unchanged (under `mutex`).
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

    // Samplers.
    std::mutex samplers_mutex;
    tsl::robin_map<u64, Sampler> samplers;
    /// Bumped (under samplers_mutex) before a sampler is destroyed: the rasterizer's memoized
    /// handles are checked against it.
    std::atomic<u64> sampler_epoch{0};
    Common::LeastRecentlyUsedCache<u64, u64> sampler_lru;
    u64 trigger_gc_samplers = 0;
    u64 pressure_gc_samplers = 0;
    u64 critical_gc_samplers = 0;

    // Write-backs.
    std::mutex download_mutex;
    std::unordered_set<ImageId> download_images;
    std::atomic<bool> downloads_queued{false}; ///< checked without the lock

    // Garbage collection.
    Common::LeastRecentlyUsedCache<ImageId, u64> lru_cache;
    u64 gc_tick = 0;
    u64 total_used_memory = 0;
    u64 trigger_gc_memory = 0;
    u64 pressure_gc_memory = 0;
    u64 critical_gc_memory = 0;
    u64 gc_second = 0;
    std::array<u64, 64> gc_tick_at_second{}; ///< gc_tick at each of the last 64 seconds
    u64 gc_evictions = 0, gc_downloads = 0;  ///< since the last pressure report
    std::chrono::steady_clock::time_point gc_report_time{};
    static inline std::atomic<u64> vram_short_until{0}; ///< steady seconds

    struct MetaInfo {
        MetaType type;
        s32 clear_mask = -1;
    };
    tsl::robin_map<VAddr, MetaInfo> surface_metas;
};

} // namespace VideoCore

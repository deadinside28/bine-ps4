// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Page-watch tracking, invalidation, and slot registration for TextureCache.
#include "textures/texture_cache.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>

#include <xxhash.h>

#include "common/assert.h"
#include "memory/fault_sites.h"
#include "memory/page_watch.h"
#include "render/bindless.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "shim/bb_env.h"

namespace VideoCore {

namespace {

[[nodiscard]] constexpr u64 AlignTo1KiB(u32 size_bytes) noexcept {
    return (static_cast<u64>(size_bytes) + 1023ull) & ~1023ull;
}

[[nodiscard]] u64 HashGuestBytes(VAddr addr, u32 size) {
    return XXH3_64bits(std::bit_cast<const u8*>(addr), size);
}

void ReleaseViewsForList(std::span<const ImageViewId> view_ids,
                         Common::SlotVector<ImageView>& pool) {
    for (const ImageViewId vid : view_ids) {
        // DeleteImage already called V2Ready::NoteImageDeleted(image_id) synchronously.
        Vulkan::Bindless::ReleaseView(static_cast<u64>(vid.index) + 1u, true);
        pool.erase(vid);
    }
}

} // namespace

void TextureCache::RegisterImage(ImageId image_id) {
    BbStats::images_registered.fetch_add(1, std::memory_order_relaxed);
    Image& img = slot_images[image_id];
    ASSERT_MSG(False(img.cache_flags & ImageFlagBits::Registered), "image registered twice");
    img.cache_flags |= ImageFlagBits::Registered;
    img.self_id = image_id;
    NoteImagesChanged(img);

    const u64 mem_bytes = AlignTo1KiB(img.info.guest_size);
    total_used_memory += mem_bytes;
    BbStats::live_image_bytes.fetch_add(mem_bytes, std::memory_order_relaxed);
    BbStats::live_images.fetch_add(1, std::memory_order_relaxed);

    img.lru_id = lru_cache.Insert(image_id, gc_tick);
    img.lru_touched_tick = gc_tick;
    ImageRegistry::ForEachPageIndex(img.info.guest_address, img.info.guest_size,
                                    [&](u64 page_idx) { registry.At(page_idx).push_back(image_id); });
}

void TextureCache::UnregisterImage(ImageId image_id) {
    Image& img = slot_images[image_id];
    ASSERT_MSG(True(img.cache_flags & ImageFlagBits::Registered), "image not registered");
    img.cache_flags &= ~ImageFlagBits::Registered;
    NoteImagesChanged(img);
    lru_cache.Free(img.lru_id);

    const u64 mem_bytes = AlignTo1KiB(img.info.guest_size);
    total_used_memory -= mem_bytes;
    BbStats::live_image_bytes.fetch_sub(mem_bytes, std::memory_order_relaxed);
    BbStats::live_images.fetch_sub(1, std::memory_order_relaxed);

    ImageRegistry::ForEachPageIndex(
        img.info.guest_address, img.info.guest_size, [&](u64 page_idx) {
            ImageRegistry::Ids* bucket = registry.Find(page_idx);
            ASSERT_MSG(bucket != nullptr, "page {:#x} of an image has no images",
                       page_idx << ImageRegistry::PageBits);
            const auto pos = std::ranges::find(*bucket, image_id);
            ASSERT_MSG(pos != bucket->end(), "image missing from page {:#x}",
                       page_idx << ImageRegistry::PageBits);
            bucket->erase(pos);
        });
}

void TextureCache::TrackImage(ImageId image_id) {
    Image& img = slot_images[image_id];
    if (False(img.cache_flags & ImageFlagBits::Registered)) {
        return;
    }
    const VAddr start = img.info.guest_address;
    const VAddr stop = start + img.info.guest_size;
    if (img.track_addr == start && img.track_addr_end == stop) {
        return;
    }
    if (ImageContent::Enabled()) {
        img.content.CpuWatchRearmed();
    }
    if (!img.IsTracked()) {
        img.track_addr = start;
        img.track_addr_end = stop;
        page_watch.WatchImage<true>(start, img.info.guest_size);
        return;
    }
    if (start < img.track_addr) {
        TrackImageHead(image_id);
    }
    if (img.track_addr_end < stop) {
        TrackImageTail(image_id);
    }
}

void TextureCache::TrackImageHead(ImageId image_id) {
    Image& img = slot_images[image_id];
    const VAddr start = img.info.guest_address;
    if (False(img.cache_flags & ImageFlagBits::Registered) || img.track_addr == start) {
        return;
    }
    ASSERT(img.track_addr != 0 && start < img.track_addr);
    const u64 delta = img.track_addr - start;
    img.track_addr = start;
    page_watch.WatchImage<true>(start, delta);
}

void TextureCache::TrackImageTail(ImageId image_id) {
    Image& img = slot_images[image_id];
    const VAddr stop = img.info.guest_address + img.info.guest_size;
    if (False(img.cache_flags & ImageFlagBits::Registered) || img.track_addr_end == stop) {
        return;
    }
    ASSERT(img.track_addr_end != 0 && img.track_addr_end < stop);
    const VAddr prev_end = img.track_addr_end;
    img.track_addr_end = stop;
    page_watch.WatchImage<true>(prev_end, stop - prev_end);
}

void TextureCache::UntrackImage(ImageId image_id) {
    Image& img = slot_images[image_id];
    if (!img.IsTracked()) {
        return;
    }
    const VAddr span_start = img.track_addr;
    const u64 span_bytes = img.track_addr_end - span_start;
    img.track_addr = 0;
    img.track_addr_end = 0;
    if (span_bytes != 0) {
        page_watch.WatchImage<false>(span_start, span_bytes);
    }
}

void TextureCache::UntrackImageHead(ImageId image_id) {
    Image& img = slot_images[image_id];
    const VAddr start = img.info.guest_address;
    if (!img.IsTracked() || start < img.track_addr) {
        return;
    }
    const VAddr next_pg = BbMem::NextPage(start);
    img.track_addr = next_pg;
    if (img.track_addr == img.track_addr_end) {
        MarkAsMaybeDirty(image_id, img);
    }
    page_watch.WatchImage<false>(start, next_pg - start);
}

void TextureCache::UntrackImageTail(ImageId image_id) {
    Image& img = slot_images[image_id];
    const VAddr stop = img.info.guest_address + img.info.guest_size;
    if (!img.IsTracked() || img.track_addr_end < stop) {
        return;
    }
    ASSERT(img.track_addr_end != 0);
    const VAddr last_pg = BbMem::PageStart(stop);
    img.track_addr_end = last_pg;
    if (img.track_addr == img.track_addr_end) {
        MarkAsMaybeDirty(image_id, img);
    }
    page_watch.WatchImage<false>(last_pg, stop - last_pg);
}

void TextureCache::MarkAsMaybeDirty(ImageId image_id, Image& image) {
    std::unique_lock<std::recursive_mutex> content_lk;
    if (ImageContent::Enabled()) {
        content_lk = ImageContent::Lock();
    }
    BumpImageStateEpoch();
    auto& state = image.Content();
    if (state.hash == 0) {
        state.hash = HashGuestBytes(image.info.guest_address, image.info.guest_size);
    }
    const auto compute_baseline = [&] {
        return HashGuestBytes(image.info.guest_address, image.info.guest_size);
    };
    if (ImageContent::Enabled()) {
        state.maybe_dirty_hash = image.content.CaptureCpuBaseline(compute_baseline);
    } else if (True(state.flags & ImageFlagBits::GpuModified) &&
               False(state.flags & ImageFlagBits::MaybeCpuDirty)) {
        state.maybe_dirty_hash = compute_baseline();
    }
    state.flags |= ImageFlagBits::MaybeCpuDirty;
    image.content.CpuChanged(ImageFlagBits::MaybeCpuDirty);
    Vulkan::V2Ready::NoteImageModified(image_id);
    UntrackImage(image_id);
}

void TextureCache::TouchImage(const Image& image) {
    if (image.lru_touched_tick == gc_tick) {
        return;
    }
    image.lru_touched_tick = gc_tick;
    lru_cache.Touch(image.lru_id, gc_tick);
}

void TextureCache::DeleteImage(ImageId image_id, bool idle_gc) {
    Image& img = slot_images[image_id];
    ASSERT_MSG(!img.IsTracked(), "image still watched");
    ASSERT_MSG(False(img.cache_flags & ImageFlagBits::Registered), "image still registered");
    Vulkan::V2Ready::NoteImageDeleted(image_id, idle_gc);

    const auto& meta = img.info.meta_info;
    for (const VAddr meta_addr : {meta.cmask_addr, meta.fmask_addr, meta.htile_addr}) {
        if (meta_addr == 0) continue;
        const auto entry = surface_metas.find(meta_addr);
        if (entry != surface_metas.end() && entry->second.image_uid == img.image_uid) {
            surface_metas.erase(entry);
        }
    }
    if (has_partial_uploads_.load(std::memory_order_relaxed)) {
        std::erase(partial_upload_ids_, image_id);
        has_partial_uploads_.store(!partial_upload_ids_.empty(), std::memory_order_release);
    }
    {
        std::scoped_lock dl_lk{download_mutex};
        download_images.erase(image_id);
    }

    scheduler.DeferOperation([this, image_id] {
        Image& doomed = slot_images[image_id];
        if (Vulkan::Bindless::ReadyTickWanted()) {
            Vulkan::Bindless::NotifyTick(scheduler.CurrentTick());
        }
        for (const auto& backing : doomed.backing_images) {
            ReleaseViewsForList(backing.image_view_ids, slot_image_views);
        }
        if (doomed.replacement) {
            BbStats::tex_replace_bytes.fetch_sub(doomed.replacement->bytes,
                                                 std::memory_order_relaxed);
            BbStats::tex_replace_images.fetch_sub(1, std::memory_order_relaxed);
            ReleaseViewsForList(doomed.replacement->view_ids, slot_image_views);
        }
        slot_images.erase(image_id);
    });
}

void TextureCache::InvalidateMemory(VAddr addr, size_t size) {
    BumpImageStateEpoch();
    std::scoped_lock lk{mutex};
    std::unique_lock<std::recursive_mutex> content_lk;
    if (ImageContent::Enabled()) {
        content_lk = ImageContent::Lock();
    }
    const VAddr pg_start = BbMem::PageStart(addr);
    const VAddr pg_end = BbMem::NextPage(addr + size - 1);
    ForEachImageInRegion(pg_start, pg_end - pg_start, [&](ImageId img_id, Image& img) {
        const VAddr start = img.info.guest_address;
        const VAddr stop = start + img.info.guest_size;
        if (img.Overlaps(addr, size)) {
            img.Content().flags |= ImageFlagBits::CpuDirty;
            img.content.CpuChanged(ImageFlagBits::CpuDirty);
            static const bool cpu_dirty_notify = !bb_env_off("BB_V2_READY_CPU_DIRTY_NOTIFY");
            if (cpu_dirty_notify) {
                Vulkan::V2Ready::NoteImageModified(img_id);
            }
            BbMem::FaultSites::NoteImage(start, img.info.guest_size, img.info.size.width,
                                         img.info.size.height,
                                         static_cast<u32>(img.info.pixel_format),
                                         static_cast<u32>(img.info.tile_mode));
            UntrackImage(img_id);
        } else if (pg_end < stop) {
            UntrackImageHead(img_id);
        } else if (start < pg_start) {
            UntrackImageTail(img_id);
        } else {
            MarkAsMaybeDirty(img_id, img);
        }
    });
}

void TextureCache::WatchImage(const Image& image, const char* what) {
    static const u64 watched_addr = [] {
        const char* env = bb_env("BB_IMAGE_WATCH");
        return env ? std::strtoull(env, nullptr, 0) : 0ull;
    }();
    if (!watched_addr || image.info.guest_address != watched_addr) {
        return;
    }
    static std::atomic<u32> log_budget{0};
    if (log_budget.fetch_add(1) < 200000u) {
        std::printf("Image watch %#llx: frame %llu %s, flags %#x, %ux%u fmt %u, image %p\n",
                    static_cast<unsigned long long>(watched_addr),
                    static_cast<unsigned long long>(
                        BbStats::frame_number.load(std::memory_order_relaxed)),
                    what, static_cast<u32>(image.Content().flags), image.info.size.width,
                    image.info.size.height, static_cast<u32>(image.info.pixel_format),
                    static_cast<const void*>(&image));
    }
}

void TextureCache::InvalidateMemoryFromGPU(VAddr address, size_t max_size) {
    std::scoped_lock lk{mutex};
    std::unique_lock<std::recursive_mutex> content_lk;
    if (ImageContent::Enabled()) {
        content_lk = ImageContent::Lock();
    }
    ForEachImageInRegion(address, 1, [&](ImageId img_id, Image& img) {
        static const bool log_sync = bb_env("BB_IMAGE_SYNC_LOG") != nullptr;
        if (log_sync) {
            static std::atomic<u32> msg_count{0};
            if (msg_count.fetch_add(1) < 200u) {
                std::printf("Image sync: GPU write %#llx+%#llx over image %#llx %ux%u fmt %u "
                            "flags %#x%s\n",
                            static_cast<unsigned long long>(address),
                            static_cast<unsigned long long>(max_size),
                            static_cast<unsigned long long>(img.info.guest_address),
                            img.info.size.width, img.info.size.height,
                            static_cast<u32>(img.info.pixel_format),
                            static_cast<u32>(img.Content().flags),
                            img.info.guest_address == address ? "" : " (not at its start: kept)");
            }
        }
        if (img.info.guest_address != address || img.info.guest_size > max_size) {
            return;
        }
        WatchImage(img, "GPU write (marked for refresh)");
        img.Content().flags |= ImageFlagBits::GpuDirty;
        img.content.CpuChanged(ImageFlagBits::GpuDirty);
        Vulkan::V2Ready::NoteImageModified(img_id);
    });
}

void TextureCache::UnmapMemory(VAddr cpu_addr, size_t size) {
    std::scoped_lock lk{mutex};
    ImageIds targets;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { targets.push_back(id); });
    for (const ImageId id : targets) {
        FreeImage(id);
    }
}

u64 TextureCache::FreeDeadImages(VAddr addr, size_t size, u64* gpu_made_bytes) {
    std::scoped_lock lk{mutex};
    ImageIds doomed;
    u64 reclaimed_bytes = 0;
    const VAddr range_end = addr + size;
    ForEachImageInRegion(addr, size, [&](ImageId id, Image& img) {
        if (img.info.guest_address < addr ||
            img.info.guest_address + img.info.guest_size > range_end) {
            return;
        }
        doomed.push_back(id);
        reclaimed_bytes += img.info.guest_size;
        if (gpu_made_bytes && True(img.Content().flags & ImageFlagBits::GpuModified)) {
            *gpu_made_bytes += img.info.guest_size;
        }
    });
    for (const ImageId id : doomed) {
        FreeImage(id);
    }
    return reclaimed_bytes;
}

} // namespace VideoCore

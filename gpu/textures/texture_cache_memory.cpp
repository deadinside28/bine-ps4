// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// GPU-to-guest writebacks and LRU garbage collection for images and samplers.
#include "textures/texture_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include <xxhash.h>

#include "bbport_free_check.h"
#include "bbport_guest_memory.h"
#include "buffers/buffer_cache.h"
#include "common/scope_exit.h"
#include "core/memory.h"
#include "render/bindless.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "shim/bb_env.h"
#include "textures/image_spares.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

constexpr u64 kMiB = 1ull << 20;
constexpr u64 kGiB = 1ull << 30;
constexpr u64 kDefaultPressureMark = kGiB + 512ull * kMiB;
constexpr u64 kDefaultCriticalMark = 3ull * kGiB;
constexpr s64 kBudgetCeiling = 8ll * static_cast<s64>(kGiB);

[[nodiscard]] u64 MonotonicSeconds() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

[[nodiscard]] boost::container::small_vector<vk::BufferImageCopy, 14> BuildDownloadCopies(
    const ImageInfo& info, u32 level_count, vk::DeviceSize base_offset) {
    const vk::ImageAspectFlags aspect =
        info.props.is_depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor;
    boost::container::small_vector<vk::BufferImageCopy, 14> regions;

    vk::BufferImageCopy base_region{};
    base_region.bufferOffset = base_offset;
    base_region.bufferRowLength = info.pitch;
    base_region.bufferImageHeight = info.size.height;
    base_region.imageSubresource =
        vk::ImageSubresourceLayers{aspect, 0u, 0u, info.resources.layers};
    base_region.imageExtent = vk::Extent3D{info.size.width, info.size.height, info.size.depth};
    regions.push_back(base_region);

    for (u32 mip = 1u; mip < level_count; ++mip) {
        const auto& layout = info.mips_layout[mip];
        if (layout.size == 0u) {
            break;
        }
        const u32 w = std::max(info.size.width >> mip, 1u);
        const u32 h = std::max(info.size.height >> mip, 1u);
        const u32 d = info.props.is_volume ? std::max(info.size.depth >> mip, 1u) : 1u;

        vk::BufferImageCopy mip_region{};
        mip_region.bufferOffset = base_offset + layout.offset;
        mip_region.bufferRowLength = layout.pitch;
        mip_region.bufferImageHeight = layout.height;
        mip_region.imageSubresource =
            vk::ImageSubresourceLayers{aspect, mip, 0u, info.resources.layers};
        mip_region.imageExtent =
            vk::Extent3D{layout.pitch ? std::min(layout.pitch, w) : w,
                         layout.height ? std::min(layout.height, h) : h, d};
        regions.push_back(mip_region);
    }
    return regions;
}

} // namespace

void TextureCache::UpdateMemoryBudget(u64 budget) {
    if (!instance.CanReportMemoryUsage()) {
        trigger_gc_memory = 0;
        pressure_gc_memory = kDefaultPressureMark;
        critical_gc_memory = kDefaultCriticalMark;
        return;
    }

    const s64 total = static_cast<s64>(budget != 0 ? budget : instance.GetTotalMemoryBudget());
    const s64 capped = std::min<s64>(total, kBudgetCeiling);
    const s64 pressure_reserve =
        std::min(capped * 6 / 10, std::max(total * 3 / 10, static_cast<s64>(2ull * kGiB)));
    pressure_gc_memory = std::max<u64>(
        std::min(total - pressure_reserve, total - static_cast<s64>(kGiB)), kDefaultPressureMark);
    critical_gc_memory = std::max<u64>(
        std::min(total - capped * 2 / 10, total - static_cast<s64>(512ull * kMiB)),
        kDefaultCriticalMark);

    static const std::pair<u64, u64> pct_caps = [] {
        unsigned long long p = 80;
        unsigned long long c = 90;
        if (const char* env = bb_env("BB_GC_SMALL_MARKS")) {
            std::sscanf(env, "%llu,%llu", &p, &c);
        }
        return std::pair<u64, u64>{std::min<u64>(p, 95), std::min<u64>(c, 97)};
    }();
    pressure_gc_memory = std::min<u64>(pressure_gc_memory, (static_cast<u64>(total) / 100u) * pct_caps.first);
    critical_gc_memory = std::min<u64>(critical_gc_memory, (static_cast<u64>(total) / 100u) * pct_caps.second);

    static const u64 custom_trigger = bb_env_int("BB_GC_TRIGGER_MB", ~0ull);
    trigger_gc_memory = (custom_trigger != ~0ull) ? (custom_trigger << 20) : 0ull;
}

void TextureCache::ProcessDownloadImages() {
    if (!downloads_queued.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock dl_lk{download_mutex};
    downloads_queued.store(false, std::memory_order_relaxed);
    for (const ImageId id : download_images) {
        DownloadImageMemory(id, true);
    }
    download_images.clear();
}

void TextureCache::DownloadImageMemory(ImageId image_id, bool sync) {
    Image& img = slot_images[image_id];
    if (False(img.Content().flags & ImageFlagBits::GpuModified) || img.HasReplacement()) {
        return;
    }

    const ImageInfo& info = img.info;
    const u32 level0_bytes = info.pitch * info.size.height * info.size.depth *
                             info.resources.layers * (info.num_bits / 8u);
    ASSERT(level0_bytes <= info.guest_size);

    const u32 levels = (!info.IsTiled() && info.skip_levels == 0) ? info.resources.levels : 1u;
    u32 span_bytes = level0_bytes;
    for (u32 mip = 1u; mip < levels; ++mip) {
        const auto& layout = info.mips_layout[mip];
        span_bytes = std::max(span_bytes, layout.offset + layout.size);
    }
    ASSERT(span_bytes <= info.guest_size);

    if (info.guest_address != 0) {
        const auto [arena_buf, arena_off] =
            buffer_cache.ObtainBuffer(info.guest_address, span_bytes, true);
        const auto arena_copies = BuildDownloadCopies(info, levels, arena_off);
        runtime.DownloadImage(&img, arena_buf, arena_copies);
        if (buffer_cache.IsInPlace(info.guest_address, span_bytes)) {
            return;
        }
    }

    const auto staging =
        runtime.GetStagingPool().Request(span_bytes, MemoryType::HostCached, 16, !sync);
    const auto copies = BuildDownloadCopies(info, levels, staging.offset);
    runtime.DownloadImage(&img, staging.buffer, copies);

    boost::container::small_vector<std::pair<u32, u32>, 14> write_spans{{0u, level0_bytes}};
    for (std::size_t idx = 1; idx < copies.size(); ++idx) {
        const auto& layout = info.mips_layout[copies[idx].imageSubresource.mipLevel];
        write_spans.emplace_back(layout.offset, layout.size);
    }

    const auto commit_to_guest = [this, base_addr = info.guest_address,
                                  write_spans](const Vulkan::StagingBufferRef& buf) {
        buf.Invalidate();
        for (const auto [off, len] : write_spans) {
            BbFreeCheck::Check(base_addr + off, len, buf.mapped + off, BbFreeCheck::ImageDownload);
            Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(base_addr + off),
                                                      buf.mapped + off, len);
            buffer_cache.InvalidateMemory(base_addr + off, len);
        }
    };

    if (sync) {
        scheduler.Finish();
        commit_to_guest(staging);
    } else {
        scheduler.DeferPriorityOperation([this, staging, commit_to_guest] {
            commit_to_guest(staging);
            runtime.GetStagingPool().FreeDeferred(staging);
        });
    }
}

bool TextureCache::KeepsGpuData(const Image& image, bool compare) {
    if (image.SafeToDownload()) {
        return true;
    }
    const auto& state = image.Content();
    if (False(state.flags & ImageFlagBits::GpuModified) ||
        (state.flags & ImageFlagBits::Dirty) != ImageFlagBits::MaybeCpuDirty) {
        return false;
    }
    if (!compare) {
        return true;
    }
    const u64 digest =
        XXH3_64bits(std::bit_cast<const u8*>(image.info.guest_address), image.info.guest_size);
    return digest == state.maybe_dirty_hash;
}

void TextureCache::NoteVramShort() {
    vram_short_until.store(MonotonicSeconds() + 30u, std::memory_order_relaxed);
}

void TextureCache::RunGarbageCollector() {
    if (TextureReplace::Enabled()) {
        const double sec = std::chrono::duration<double>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        TextureReplace::Poll(sec);
    }
    SCOPE_EXIT {
        ++gc_tick;
    };
    GarbageCollectImages();
    GarbageCollectSamplers();
}

void TextureCache::GarbageCollectImages() {
    if (instance.CanReportMemoryUsage()) {
        total_used_memory = instance.GetDeviceMemoryUsage();
        static const u64 forced_budget = bb_env_int("BB_GC_BUDGET_MB", 0) << 20;
        if (instance.IsIntegrated() || forced_budget != 0) {
            const u64 cur_budget =
                forced_budget != 0 ? forced_budget : instance.GetDeviceMemoryBudgetNow();
            if (cur_budget != 0) {
                trigger_gc_memory = (cur_budget / 10u) * 7u;
                pressure_gc_memory = (cur_budget / 100u) * 85u;
                critical_gc_memory = (cur_budget / 100u) * 95u;
            }
        }
    }

    BbStats::gc_used_bytes.store(total_used_memory, std::memory_order_relaxed);
    BbStats::gc_trigger_bytes.store(trigger_gc_memory, std::memory_order_relaxed);
    BbStats::gc_critical_bytes.store(critical_gc_memory, std::memory_order_relaxed);

    u64 pressure_mark = pressure_gc_memory;
    u64 critical_mark = critical_gc_memory;
    if (instance.CanReportMemoryUsage() && !instance.IsIntegrated() && BbGuestMemory::LayerMemory()) {
        const u64 budget = instance.GetTotalMemoryBudget();
        const u64 floor = BufferCache::LayerMirrorFloor(budget);
        const u64 mirrors = BbStats::residency_alloc_bytes.load(std::memory_order_relaxed);
        if (mirrors < floor && BbStats::mirror_copies_waiting.load(std::memory_order_relaxed)) {
            const u64 deficit = std::min(floor - mirrors, BufferCache::LayerMirrorHeadroom(budget));
            pressure_mark -= std::min(deficit, pressure_mark / 2u);
            critical_mark -= std::min(deficit, critical_mark / 2u);
        }
    }

    const u64 now_sec = MonotonicSeconds();
    if (now_sec != gc_second) {
        gc_second = now_sec;
        static const bool track_live_budget = !bb_env_off("BB_GC_LIVE_BUDGET");
        if (track_live_budget && instance.CanReportMemoryUsage() && !instance.IsIntegrated() &&
            instance.GetTotalMemoryBudget() <= (4ull * kGiB)) {
            if (const u64 cur_budget = instance.GetDeviceMemoryBudgetNow(); cur_budget != 0) {
                UpdateMemoryBudget(cur_budget);
                pressure_gc_memory = std::min<u64>(pressure_gc_memory, (cur_budget / 100u) * 75u);
                critical_gc_memory = std::min<u64>(critical_gc_memory, (cur_budget / 100u) * 85u);
            }
        }

        const u64 total_budget = instance.GetTotalMemoryBudget();
        HostImage::TrimRecycled(total_used_memory >= critical_mark   ? 0ull
                                : total_used_memory >= pressure_mark ? total_budget / 16u
                                                                     : total_budget / 8u);
        ImageSpares::Trim(total_used_memory >= critical_mark   ? 0ull
                          : total_used_memory >= pressure_mark ? total_budget / 64u
                                                               : total_budget / 32u);

        if (instance.CanReportMemoryUsage() && !instance.IsIntegrated()) {
            const u64 cur_budget = instance.GetDeviceMemoryBudgetNow();
            if (cur_budget != 0 && total_used_memory >= (cur_budget / 100u) * 92u &&
                vram_short_until.load(std::memory_order_relaxed) < now_sec + 2u) {
                vram_short_until.store(now_sec + 2u, std::memory_order_relaxed);
            }
        }
        BbStats::coarse_second.store(static_cast<u32>(now_sec), std::memory_order_relaxed);
        ReportPartialUploads();
        gc_tick_at_second[now_sec % gc_tick_at_second.size()] = gc_tick;
    }

    if (BbToggle::Disabled(BbToggle::TextureCollector) || total_used_memory < trigger_gc_memory) {
        return;
    }

    static const u64 idle_sec = std::clamp<u64>(bb_env_int("BB_GC_IDLE_SECONDS", 20), 1, 63);
    static const u64 pressure_idle_sec =
        std::clamp<u64>(bb_env_int("BB_GC_PRESSURE_IDLE_SECONDS", 5), 0, 63);
    const auto tick_at_age = [&](u64 age_sec) {
        return gc_tick_at_second[(now_sec - age_sec) % gc_tick_at_second.size()];
    };
    const u64 normal_cutoff_tick = tick_at_age(idle_sec);

    std::scoped_lock lk{mutex};
    bool is_pressured = false;
    bool is_aggressive = false;
    u64 cutoff_tick = 0;
    std::size_t budget_deletions = 0;
    u32 probe_count = 0;

    const auto configure_pass = [&](bool allow_aggressive, bool emergency = false) {
        is_pressured = total_used_memory >= pressure_mark;
        is_aggressive = allow_aggressive && total_used_memory >= critical_mark;
        const u64 tick_lag = is_aggressive ? 160ull : (is_pressured ? 80ull : 16ull);
        cutoff_tick = gc_tick - std::min<u64>(tick_lag, gc_tick);
        if (!is_pressured && !is_aggressive) {
            cutoff_tick = std::min(cutoff_tick, normal_cutoff_tick);
        } else if (!emergency && now_sec >= vram_short_until.load(std::memory_order_relaxed)) {
            cutoff_tick = std::min(cutoff_tick, tick_at_age(is_aggressive ? 1ull : pressure_idle_sec));
        }
        budget_deletions = is_aggressive ? 40u : (is_pressured ? 20u : 10u);
        probe_count = 0;
    };

    const auto evict_step = [&](ImageId id) -> bool {
        if (budget_deletions == 0 || ++probe_count > 256u) {
            return true;
        }
        Image& img = slot_images[id];
        static const bool gc_v2_ready_touch = !bb_env_off("BB_GC_V2_READY_TOUCH");
        if (gc_v2_ready_touch) {
            const u64 max_age_sec =
                is_aggressive ? 1ull : (is_pressured ? pressure_idle_sec : idle_sec);
            if (Vulkan::V2Ready::IsImageUsedWithinSeconds(id, now_sec, max_age_sec)) {
                lru_cache.Touch(img.lru_id, gc_tick);
                return false;
            }
        }
        const bool needs_writeback = KeepsGpuData(img, is_pressured && !img.info.IsTiled());
        if ((needs_writeback && img.info.IsTiled()) || (needs_writeback && !is_pressured)) {
            lru_cache.Touch(img.lru_id, gc_tick);
            BbStats::gc_kept_images.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        --budget_deletions;
        if (needs_writeback) {
            DownloadImageMemory(id, true);
            ++gc_downloads;
        }
        ++gc_evictions;
        BbStats::gc_freed_images.fetch_add(1, std::memory_order_relaxed);
        FreeImage(id, true);
        if (total_used_memory < critical_mark) {
            if (is_aggressive) {
                budget_deletions >>= 2;
                is_aggressive = false;
                return false;
            }
            if (is_pressured && total_used_memory < pressure_mark) {
                budget_deletions >>= 1;
                is_pressured = false;
            }
        }
        return false;
    };

    configure_pass(false);
    lru_cache.ForEachItemBelow(cutoff_tick, evict_step);
    if (total_used_memory >= critical_mark) {
        configure_pass(true);
        lru_cache.ForEachItemBelow(cutoff_tick, evict_step);
    }
    if (total_used_memory >= critical_mark) {
        configure_pass(true, true);
        lru_cache.ForEachItemBelow(cutoff_tick, evict_step);
    }

    if (is_pressured || gc_downloads != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - gc_report_time >= std::chrono::seconds{5}) {
            std::printf("Texture cache: memory pressure, %llu of %llu MiB (critical %llu): "
                        "%llu images evicted, %llu written back since the last report\n",
                        static_cast<unsigned long long>(total_used_memory >> 20),
                        static_cast<unsigned long long>(pressure_mark >> 20),
                        static_cast<unsigned long long>(critical_mark >> 20),
                        static_cast<unsigned long long>(gc_evictions),
                        static_cast<unsigned long long>(gc_downloads));
            gc_report_time = now;
            gc_evictions = 0;
            gc_downloads = 0;
        }
    }
}

void TextureCache::GarbageCollectSamplers() {
    const u64 count = samplers.size();
    if (count < trigger_gc_samplers) {
        return;
    }
    std::scoped_lock lk{samplers_mutex};
    std::size_t budget = 0;
    u64 cutoff = 0;

    const auto setup_pass = [&](bool allow_aggressive) {
        const bool pressured = count >= pressure_gc_samplers;
        const bool aggressive = allow_aggressive && count >= critical_gc_samplers;
        cutoff = gc_tick - std::min<u64>(aggressive ? 160ull : (pressured ? 80ull : 16ull), gc_tick);
        budget = aggressive ? 40u : (pressured ? 20u : 10u);
    };

    const auto evict_sampler = [&](u64 key) -> bool {
        if (budget == 0) {
            return true;
        }
        --budget;
        sampler_epoch.fetch_add(1, std::memory_order_release);
        if (Vulkan::Bindless::ReadyTickWanted()) {
            Vulkan::Bindless::NotifyTick(scheduler.CurrentTick());
        }
        auto it = samplers.find(key);
        Vulkan::Bindless::ReleaseSampler(it->second.Handle());
        sampler_lru.Free(it->second.lru_id);
        samplers.erase(it);
        return false;
    };

    setup_pass(false);
    sampler_lru.ForEachItemBelow(cutoff, evict_sampler);
    if (count >= critical_gc_samplers) {
        setup_pass(true);
        sampler_lru.ForEachItemBelow(cutoff, evict_sampler);
    }
}

} // namespace VideoCore

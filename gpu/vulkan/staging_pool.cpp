// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/staging_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "common/alignment.h"
#include "common/assert.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan {

using VideoCore::MemoryType;

namespace {

constexpr u64 kMiB = 1ull << 20;
constexpr u64 kSegmentBytes = 16ull * kMiB;
constexpr u64 kIdleFrameTTL = 3000ull;
constexpr u64 kInitialUploadSegments = 8ull;
constexpr u64 kMinSliceAlignment = 256ull;
constexpr u64 kWholeAllocGranule = kMiB;

[[nodiscard]] u64 SteadyNowMs() {
    using namespace std::chrono;
    return duration_cast<duration<u64, std::milli>>(steady_clock::now().time_since_epoch()).count();
}

[[nodiscard]] constexpr bool IsHostVisible(MemoryType kind) noexcept {
    return kind != MemoryType::DeviceLocal;
}

[[nodiscard]] StagingBufferRef MakeRef(VideoCore::Buffer& buf, u64 off, u64 len,
                                       MemoryType kind) noexcept {
    u8* ptr = buf.mapped_data.empty() ? nullptr : (buf.mapped_data.data() + off);
    return StagingBufferRef{
        .mapped = ptr,
        .buffer = &buf,
        .offset = off,
        .size = len,
        .type = kind,
    };
}

template <typename Entry>
void StampEntry(Entry& entry, u64 tick, u64 frame) {
    entry.stamp.last_tick = tick;
    entry.stamp.last_frame = frame;
    entry.stamp.last_ms = SteadyNowMs();
}

} // namespace

StagingBufferPool::StagingBufferPool(const Instance& vk_instance, Scheduler& sched)
    : instance{vk_instance}, scheduler{sched} {
    const char* env_keep = bb_env("BB_STAGING_KEEP_MB");
    const u64 keep_bytes = (env_keep ? std::strtoull(env_keep, nullptr, 10) : 512ull) * kMiB;
    keep_segments = keep_bytes / kSegmentBytes;

    auto& upload_segments = segments[static_cast<std::size_t>(MemoryType::HostUncached)];
    for (u64 i = 0; i < kInitialUploadSegments; ++i) {
        auto& mapped = NewSegment(upload_segments, MemoryType::HostUncached).buffer->mapped_data;
        std::ranges::fill(mapped, u8{0});
    }
}

StagingBufferPool::~StagingBufferPool() = default;

StagingBufferRef StagingBufferPool::Request(u64 byte_size, MemoryType mem_type, u64 alignment,
                                            bool deferred) {
    if (!deferred && byte_size <= kSegmentBytes) {
        return FromSegments(segments[static_cast<std::size_t>(mem_type)], byte_size, alignment,
                            mem_type);
    }
    return FromWhole(byte_size, mem_type, deferred);
}

StagingBufferPool::Segment& StagingBufferPool::NewSegment(Segments& pool, MemoryType mem_type) {
    auto buf = std::make_unique<VideoCore::Buffer>(instance, 0ull, kSegmentBytes, mem_type,
                                                   "StagingBufferPool:Segment");
    return pool.list.emplace_back(Segment{
        .buffer = std::move(buf),
        .used = 0ull,
        .stamp = {0ull, frame, SteadyNowMs()},
    });
}

StagingBufferRef StagingBufferPool::FromSegments(Segments& pool, u64 byte_size, u64 alignment,
                                                 MemoryType mem_type) {
    u64 slice_align = std::max(alignment, kMinSliceAlignment);
    if (IsHostVisible(mem_type)) {
        const u64 atom = std::max<u64>(instance.NonCoherentAtomSize(), 1ull);
        byte_size = Common::AlignUp(byte_size, atom);
        slice_align = std::lcm(slice_align, atom);
    }

    const auto fits_in = [byte_size, slice_align](const Segment& seg) noexcept {
        return Common::AlignUp(seg.used, slice_align) + byte_size <= kSegmentBytes;
    };

    Segment* target = pool.list.empty() ? nullptr : &pool.list[pool.current];
    if (target == nullptr || !fits_in(*target)) {
        target = nullptr;
        const std::size_t total = pool.list.size();
        for (std::size_t delta = 1; delta <= total; ++delta) {
            const std::size_t slot = (pool.current + delta) % total;
            Segment& cand = pool.list[slot];
            if (cand.stamp.last_tick != 0ull && !scheduler.IsFree(cand.stamp.last_tick)) {
                continue;
            }
            cand.used = 0ull;
            pool.current = slot;
            target = &cand;
            break;
        }
        if (target == nullptr) {
            pool.current = pool.list.size();
            target = &NewSegment(pool, mem_type);
        }
    }

    const u64 start_off = Common::AlignUp(target->used, slice_align);
    target->used = start_off + byte_size;
    StampEntry(*target, scheduler.CurrentTick(), frame);
    return MakeRef(*target->buffer, start_off, byte_size, mem_type);
}

StagingBufferRef StagingBufferPool::FromWhole(u64 byte_size, MemoryType mem_type, bool deferred) {
    auto& pool = wholes[static_cast<std::size_t>(mem_type)];
    Whole* best = nullptr;
    for (Whole& cand : pool) {
        const u64 cap = cand.buffer->SizeBytes();
        if (cand.held || cap < byte_size || cap * 2ull > byte_size * 3ull) {
            continue;
        }
        if (cand.stamp.last_tick != 0ull && !scheduler.IsFree(cand.stamp.last_tick)) {
            continue;
        }
        if (best == nullptr || cap < best->buffer->SizeBytes()) {
            best = &cand;
        }
    }
    if (best == nullptr) {
        auto buf = std::make_unique<VideoCore::Buffer>(
            instance, 0ull, Common::AlignUp(byte_size, kWholeAllocGranule), mem_type,
            "StagingBufferPool:Whole");
        best = &pool.emplace_back(Whole{.buffer = std::move(buf)});
    }
    best->held = deferred;
    StampEntry(*best, scheduler.CurrentTick(), frame);
    return MakeRef(*best->buffer, 0ull, byte_size, mem_type);
}

void StagingBufferPool::FreeDeferred(const StagingBufferRef& handle) {
    auto& pool = wholes[static_cast<std::size_t>(handle.type)];
    const auto it = std::ranges::find_if(
        pool, [&](const Whole& entry) { return entry.buffer.get() == handle.buffer; });
    ASSERT_MSG(it != pool.end() && it->held, "FreeDeferred of memory not held");
    it->held = false;
    StampEntry(*it, scheduler.CurrentTick(), frame);
}

void StagingBufferPool::TickFrame() {
    ++frame;
    for (std::size_t idx = 0; idx < kMemoryTypeSlots; ++idx) {
        TrimIdle(static_cast<MemoryType>(idx));
    }
}

void StagingBufferPool::TrimIdle(MemoryType mem_type) {
    static const u64 vram_ms_ttl = [] {
        const char* env = bb_env("BB_STAGING_VRAM_IDLE_MS");
        return (env && *env) ? std::strtoull(env, nullptr, 10) : 3000ull;
    }();
    const u64 ttl_frames =
        (mem_type == MemoryType::DeviceLocal) ? (kIdleFrameTTL / 10ull) : kIdleFrameTTL;
    const u64 now_ms = SteadyNowMs();
    const auto stale_and_idle = [this, mem_type, ttl_frames, now_ms](const auto& slot) {
        const bool by_frames = (frame - slot.stamp.last_frame) >= ttl_frames;
        const bool by_vram_ms = (mem_type == MemoryType::DeviceLocal && vram_ms_ttl != 0ull) &&
                                ((now_ms - slot.stamp.last_ms) >= vram_ms_ttl);
        if (!by_frames && !by_vram_ms) {
            return false;
        }
        return slot.stamp.last_tick == 0ull || scheduler.IsFree(slot.stamp.last_tick);
    };

    Segments& seg_pool = segments[static_cast<std::size_t>(mem_type)];
    const std::size_t min_keep =
        static_cast<std::size_t>((mem_type == MemoryType::HostUncached) ? keep_segments : 0ull);
    for (std::size_t i = seg_pool.list.size(); i > 0 && seg_pool.list.size() > min_keep;) {
        --i;
        if (i == seg_pool.current || !stale_and_idle(seg_pool.list[i])) {
            continue;
        }
        seg_pool.list.erase(seg_pool.list.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < seg_pool.current) {
            --seg_pool.current;
        }
    }

    auto& whole_pool = wholes[static_cast<std::size_t>(mem_type)];
    std::erase_if(whole_pool, [&](const Whole& w) { return !w.held && stale_and_idle(w); });
}

} // namespace Vulkan

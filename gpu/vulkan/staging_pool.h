// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine vulkan: segmented and dedicated staging memory allocator for GPU uploads/readbacks.
#pragma once

#include "common/types.h"
#include "buffers/buffer.h"

#include <vector>
#include <memory>
#include <array>

namespace Vulkan {

class Instance;
class Scheduler;

struct StagingBufferRef {
    u8* mapped{};
    VideoCore::Buffer* buffer{};
    u64 offset{};
    u64 size{};
    VideoCore::MemoryType type{};

    void Invalidate() const noexcept {
        if (!buffer) {
            return;
        }
        buffer->Invalidate(offset, size);
    }
    void Flush() const noexcept {
        if (!buffer) {
            return;
        }
        buffer->Flush(offset, size);
    }
};

class StagingBufferPool {
public:
    StagingBufferPool(const StagingBufferPool&) = delete;
    StagingBufferPool& operator=(const StagingBufferPool&) = delete;
    StagingBufferPool(StagingBufferPool&&) = delete;
    StagingBufferPool& operator=(StagingBufferPool&&) = delete;

    explicit StagingBufferPool(const Instance& vk_instance, Scheduler& sched);
    ~StagingBufferPool();

    void TickFrame();
    void FreeDeferred(const StagingBufferRef& handle);
    [[nodiscard]] StagingBufferRef Request(u64 byte_size, VideoCore::MemoryType mem_type,
                                           u64 alignment = 0, bool deferred = false);

private:
    static constexpr std::size_t kMemoryTypeSlots = 3;

    struct RetentionStamp {
        u64 last_tick{};
        u64 last_frame{};
        u64 last_ms{};
    };

    struct Whole {
        std::unique_ptr<VideoCore::Buffer> buffer;
        RetentionStamp stamp;
        bool held{};
    };

    struct Segment {
        std::unique_ptr<VideoCore::Buffer> buffer;
        u64 used{};
        RetentionStamp stamp;
    };

    struct Segments {
        std::vector<Segment> list;
        std::size_t current{};
    };

    void TrimIdle(VideoCore::MemoryType mem_type);
    Segment& NewSegment(Segments& pool, VideoCore::MemoryType mem_type);
    StagingBufferRef FromWhole(u64 byte_size, VideoCore::MemoryType mem_type, bool deferred);
    StagingBufferRef FromSegments(Segments& pool, u64 byte_size, u64 alignment,
                                  VideoCore::MemoryType mem_type);

    const Instance& instance;
    Scheduler& scheduler;
    u64 keep_segments{};
    u64 frame{};
    std::array<Segments, kMemoryTypeSlots> segments{};
    std::array<std::vector<Whole>, kMemoryTypeSlots> wholes{};
};

} // namespace Vulkan

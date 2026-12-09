// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for segmented and
// dedicated staging memory allocation, bridging `VideoCore::Buffer` in Task 1.
#pragma once

#include <bine/gpu_vulkan_abi.h>

#include "buffers/buffer.h"
#include "common/types.h"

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

    void TickFrame() {
        api_->staging_pool_tick_frame(handle_);
    }

    void FreeDeferred(const StagingBufferRef& ref) {
        BineVkStagingSlice slice{};
        bine_vk_staging_slice_init(&slice);
        slice.mapped = ref.mapped;
        slice.user_buffer = ref.buffer;
        slice.vk_buffer = ref.buffer
                              ? static_cast<BineGpuVkBuffer>(
                                    static_cast<VkBuffer>(ref.buffer->Handle()))
                              : static_cast<BineGpuVkBuffer>(VK_NULL_HANDLE);
        slice.offset = ref.offset;
        slice.size = ref.size;
        slice.memory_type = static_cast<uint32_t>(ref.type);
        api_->staging_pool_free_deferred(handle_, &slice);
    }

    [[nodiscard]] StagingBufferRef Request(u64 byte_size, VideoCore::MemoryType mem_type,
                                           u64 alignment = 0, bool deferred = false) {
        BineVkStagingSlice slice{};
        (void)api_->staging_pool_request(handle_, byte_size, static_cast<uint32_t>(mem_type),
                                         alignment, deferred ? 1 : 0, &slice);
        return StagingBufferRef{
            .mapped = slice.mapped,
            .buffer = static_cast<VideoCore::Buffer*>(slice.user_buffer),
            .offset = slice.offset,
            .size = slice.size,
            .type = static_cast<VideoCore::MemoryType>(slice.memory_type),
        };
    }

private:
    struct BridgeContext {
        const Instance* instance{nullptr};
        Scheduler* scheduler{nullptr};
    };

    const BineGpuVulkanApi* api_{nullptr};
    BineVkStagingPoolHandle handle_{nullptr};
    BridgeContext bridge_{};
    BineVkStagingTickOps tick_ops_{};
    BineVkStagingBufferOps buffer_ops_{};
};

} // namespace Vulkan

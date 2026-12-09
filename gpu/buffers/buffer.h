// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: thin C++ adapters over `bine-sdk/include/bine/gpu_resources_abi.h` for `Buffer`
// and `StreamBuffer`. All hot-path getters (`Handle`, `BufferDeviceAddress`, `SizeBytes`, `Offset`,
// `CpuAddr`, `Valid`, `IsInBounds`, `mapped_data`) read inline from cached POD fields (~0 ns).
#pragma once

#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include <bine/gpu_resources_abi.h>

#include "buffers/memory_model.h"
#include "common/assert.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Scheduler;
class Instance;
} // namespace Vulkan

VK_DEFINE_HANDLE(VmaAllocation)

namespace VideoCore {

enum class MemoryType : u8 {
    DeviceLocal = 0,
    HostUncached = 1,
    HostCached = 2,
    Stream = 3,
    Sparse = 4,
};

void DrainHostWriteCombine() noexcept;

[[nodiscard]] constexpr bool NeedsWriteCombineDrain(bool bine_hasMapping, bool bine_isCoherent,
                                                    bool bine_isHostCached) noexcept {
    return bine_hasMapping && bine_isCoherent && !bine_isHostCached;
}

constexpr vk::BufferUsageFlags ReadFlags =
    (vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
     vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eTransferSrc |
     vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress);

constexpr vk::BufferUsageFlags AllFlags =
    (vk::BufferUsageFlagBits::eStorageBuffer | ReadFlags | vk::BufferUsageFlagBits::eTransferDst);

struct BufferHandleMirror final {
    vk::Buffer buffer{};
    vk::DeviceAddress bda_addr{};
};

struct VramOnlyScope {
    VramOnlyScope();
    ~VramOnlyScope();
    VramOnlyScope(const VramOnlyScope&) = delete;
    VramOnlyScope& operator=(const VramOnlyScope&) = delete;
    bool previous;
};

struct Buffer {
    Buffer(const Vulkan::Instance& bine_instance, VAddr bine_cpuAddr, u64 bine_sizeBytes,
           MemoryType bine_type, std::string_view bine_debugName = "");
    Buffer(const Vulkan::Instance& bine_instance, u64 bine_sizeBytes, vk::DeviceMemory bine_memory,
           std::string_view bine_debugName);
    explicit Buffer(const BineGpuBufferState& borrowed_state) noexcept;
    virtual ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    [[nodiscard]] bool IsInBounds(VAddr bine_addr, u64 bine_size) const noexcept {
        return bine_addr >= cpu_addr && bine_addr + bine_size <= cpu_addr + size_bytes;
    }
    [[nodiscard]] bool Valid() const noexcept {
        return buffer.buffer != VK_NULL_HANDLE;
    }
    [[nodiscard]] VAddr CpuAddr() const noexcept {
        return cpu_addr;
    }
    [[nodiscard]] u64 Offset(VAddr bine_addr) const noexcept {
        return bine_addr - cpu_addr;
    }
    vk::DeviceAddress BufferDeviceAddress() const noexcept {
        ASSERT_MSG(buffer.bda_addr != 0, "buffer has no device address");
        return buffer.bda_addr;
    }
    vk::Buffer Handle() const noexcept {
        return buffer.buffer;
    }
    size_t SizeBytes() const noexcept {
        return size_bytes;
    }

    virtual void Flush(u64 bine_offset, u64 bine_size);
    virtual void Invalidate(u64 bine_offset, u64 bine_size);

    std::span<u8> mapped_data{};
    bool is_coherent{};
    bool is_host_cached{};
    VAddr cpu_addr = 0;
    size_t size_bytes = 0;
    MemoryType mem_type{MemoryType::DeviceLocal};
    bool is_arena = false;
    bool is_chunk_buffer = false;
    u64 alloc_bytes = 0;
    BufferHandleMirror buffer{};

protected:
    void SyncFromAbiState(const BineGpuBufferState& st) noexcept;

    const BineGpuResourcesApi* api_{nullptr};
    BineGpuBufferHandle abi_handle_{nullptr};
};

struct StreamBuffer : public Buffer {
    StreamBuffer(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                 MemoryType bine_memType, u64 bine_sizeBytes);
    ~StreamBuffer() override;

    StreamBuffer(const StreamBuffer&) = delete;
    StreamBuffer& operator=(const StreamBuffer&) = delete;

    void Flush(u64 bine_offset, u64 bine_size) override;
    void Invalidate(u64 bine_offset, u64 bine_size) override;

    std::pair<u8*, u64> Map(u64 bine_size, u64 bine_alignment = 0, bool bine_allowWait = true);
    void Commit();
    std::optional<u64> Reserve(u64 bine_size, u64 bine_alignment = 0, bool bine_allowWait = true);

    [[nodiscard]] u64 LastTick() const noexcept;
    [[nodiscard]] u64 Lap() const noexcept;
    [[nodiscard]] bool Touch(u64 bine_offset, u64 bine_size, u64 bine_expectedLap,
                             u64 bine_tick) noexcept;

    u64 Copy(auto bine_src, size_t bine_size, size_t bine_alignment = 0) {
        const auto [data, offset] = Map(bine_size, bine_alignment);
        ASSERT_MSG(data, "stream buffer: no room for {:#x} bytes", bine_size);
        std::memcpy(data, reinterpret_cast<const void*>(bine_src), bine_size);
        Commit();
        return offset;
    }

private:
    BineGpuStreamBufferHandle stream_handle_{nullptr};
    u64 cached_last_tick_{0};
    u64 cached_lap_{1};
};

} // namespace VideoCore

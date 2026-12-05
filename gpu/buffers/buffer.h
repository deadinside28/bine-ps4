// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: Vulkan buffers with their memory: VMA allocations (device local, upload,
// readback, stream), sparse arenas (blocks bound on demand), and buffers over guest memory chunks
// owned elsewhere. StreamBuffer: a ring of host-visible memory for per-draw data.
#pragma once

#include <array>
#include <cstring>
#include <span>
#include <mutex>
#include <optional>
#include <utility>
#include <string_view>

#include "buffers/memory_model.h"
#include "common/assert.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Scheduler;
class Instance;
} // namespace Vulkan

struct VmaAllocation_T;
struct VmaAllocator_T;
struct VmaAllocationInfo;
using VmaAllocation = VmaAllocation_T*;
using VmaAllocator = VmaAllocator_T*;

namespace VideoCore {

enum class MemoryType : u8 {
    DeviceLocal = 0,  ///< VRAM
    HostUncached = 1, ///< host visible, for uploads (write-combined)
    HostCached = 2,   ///< host visible and cached, for readbacks
    Stream = 3,       ///< device local and host visible if there is such memory, else host
    Sparse = 4,       ///< no memory: blocks bound later (arenas)
};

/// Drains CPU write-combining (USWC) store buffers so host writes to ReBAR / HostUncached memory
/// are globally visible before cross-thread queue submissions or GPU reads.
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

/// A buffer handle with its VMA allocation (none for sparse and external buffers).
struct BufferAllocation final {
    BufferAllocation(vk::Device bine_device, VmaAllocator bine_allocator);
    ~BufferAllocation();
    BufferAllocation(const BufferAllocation&) = delete;
    BufferAllocation& operator=(const BufferAllocation&) = delete;
    BufferAllocation(BufferAllocation&& bine_other) noexcept;
    BufferAllocation& operator=(BufferAllocation&& bine_other) noexcept;

    /// Creates the buffer (sparse ones bound to nothing yet); fills `out_info` for allocations.
    void Create(vk::BufferCreateInfo& bine_createInfo, MemoryType bine_type, VmaAllocationInfo* bine_outInfo);
    void Destroy();

    VmaAllocator allocator;
    VmaAllocation allocation{};
    vk::Buffer buffer{};
    vk::DeviceAddress bda_addr{};
    vk::Device device;
};

/// While it lives, DeviceLocal buffers made on this thread are device-local memory or none: a failed
/// allocation leaves the Buffer !Valid() instead of falling back to system memory (mirrors that
/// landed in system memory when VRAM was full: copies over the bus for nothing, 2026-10-26).
struct VramOnlyScope {
    VramOnlyScope();
    ~VramOnlyScope();
    VramOnlyScope(const VramOnlyScope&) = delete;
    VramOnlyScope& operator=(const VramOnlyScope&) = delete;
    bool previous;
};

struct Buffer {
    Buffer(const Vulkan::Instance& bine_instance, VAddr bine_cpuAddr, u64 bine_sizeBytes, MemoryType bine_type,
           std::string_view bine_debugName = "");
    /// Over memory owned elsewhere (a guest memory chunk, exported): transfers and texel and
    /// storage reads; with the layer's memory module vertex, index, indirect data and device
    /// addresses too.
    Buffer(const Vulkan::Instance& bine_instance, u64 bine_sizeBytes, vk::DeviceMemory bine_memory,
           std::string_view bine_debugName);
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&&) = default;
    Buffer& operator=(Buffer&&) = default;

    [[nodiscard]] bool IsInBounds(VAddr bine_addr, u64 bine_size) const noexcept {
        return bine_addr >= cpu_addr && bine_addr + bine_size <= cpu_addr + size_bytes;
    }
    /// False when made in a VramOnlyScope without room in VRAM (no handle, no memory).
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
    vk::Buffer Handle() const noexcept { return buffer.buffer; }
    size_t SizeBytes() const { return size_bytes; }

    /// Host writes in [offset, offset + size) made visible to the device (non-coherent memory).
    void Flush(u64 bine_offset, u64 bine_size);
    /// Device writes made visible to the host.
    void Invalidate(u64 bine_offset, u64 bine_size);

    std::span<u8> mapped_data{};
    bool is_coherent{};
    bool is_host_cached{};
    VAddr cpu_addr = 0;
    size_t size_bytes = 0;
    MemoryType mem_type{MemoryType::DeviceLocal};
    /// BufferCache's own kinds, set where it makes them: an address-space arena, a guest memory
    /// chunk's buffer (cleared when the chunk retires). IsReadBindingReusable asks these instead
    /// of scanning its 4096 chunk slots per binding (34 % of a pass worker in inFAMOUS).
    bool is_arena = false;
    bool is_chunk_buffer = false;
    /// Bytes the allocation holds when more than size_bytes (a pooled mirror, BufferCache::LayerNewMirror).
    u64 alloc_bytes = 0;
    BufferAllocation buffer;
};

/// A ring of memory handed out front to back. The ring is cut into Sections; each remembers the
/// newest submission (scheduler tick) that used it. Space within the section in use is a bump of
/// the cursor; entering the next section is the only point where the GPU must be done with what
/// that section held one lap earlier. Nothing is kept per request.
struct StreamBuffer : public Buffer {
    StreamBuffer(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                 MemoryType bine_memType, u64 bine_sizeBytes);

    /// Space for `size` bytes (to be followed by Commit): its pointer (null for memory not
    /// mapped) and offset; {null, 0} when it would have to wait and `allow_wait` is false.
    std::pair<u8*, u64> Map(u64 bine_size, u64 bine_alignment = 0, bool bine_allowWait = true);
    /// The mapped space is written: visible to the GPU, used by the current submission.
    void Commit();
    /// Map and Commit without a write.
    std::optional<u64> Reserve(u64 bine_size, u64 bine_alignment = 0, bool bine_allowWait = true);
    /// The submission tick of the last commit (0: never used).
    [[nodiscard]] u64 LastTick() const noexcept {
        return last_tick;
    }
    /// Monotonic lap counter of the ring (increments each time Prepare wraps to offset 0).
    [[nodiscard]] u64 Lap() const noexcept {
        return lap;
    }
    /// Marks an existing region [offset, offset + size) from `expected_lap` as used again by
    /// `tick`, extending its section hold so a future lap waits for `tick`.
    [[nodiscard]] bool Touch(u64 bine_offset, u64 bine_size, u64 bine_expectedLap,
                             u64 bine_tick) noexcept {
        std::scoped_lock bine_lock{mutex};
        if (bine_expectedLap != lap || bine_size == 0 || bine_offset + bine_size > cursor) {
            return false;
        }
        const u32 first = SectionOf(bine_offset);
        const u32 last = SectionOf(bine_offset + bine_size - 1);
        for (u32 section = first; section <= last && section < Sections; ++section) {
            section_ticks[section] = std::max(section_ticks[section], bine_tick);
        }
        last_tick = std::max(last_tick, bine_tick);
        return true;
    }
    /// Copies `size` bytes from `src` into new space; its offset.
    u64 Copy(auto bine_src, size_t bine_size, size_t bine_alignment = 0) {
        const auto [data, offset] = Map(bine_size, bine_alignment);
        ASSERT_MSG(data, "stream buffer: no room for {:#x} bytes", bine_size);
        std::memcpy(data, reinterpret_cast<const void*>(bine_src), bine_size);
        Commit();
        return offset;
    }

private:
    static constexpr u32 Sections = 64;
    /// Finds room for the next `size` bytes (pending_offset, pending_size); false when it would
    /// have to wait for the GPU and may not.
    bool Prepare(u64 bine_size, u64 bine_alignment, bool bine_allowWait);
    /// The pending space is used by the current submission.
    void Advance();
    /// The section `offset` falls in: a shift for the usual rings (a 128/32 MiB ring over 64
    /// sections), the division for a section size that is not a power of two.
    [[nodiscard]] u32 SectionOf(u64 bine_offset) const noexcept {
        return section_shift != 0xFF ? u32(bine_offset >> section_shift)
                                     : static_cast<u32>(bine_offset / section_bytes);
    }

    Vulkan::Scheduler& scheduler;
    vk::DeviceSize atom_size{};
    u64 section_bytes = 1;
    u8 section_shift = 0xFF; ///< log2(section_bytes) when a power of two, else 0xFF
    std::array<u64, Sections> section_ticks{}; ///< newest submission in each (0: none)
    u32 claimed = 0;      ///< sections [0, claimed) belong to the current lap
    u64 cursor = 0;       ///< the next free byte of the current lap
    u64 pending_offset = 0;
    u64 pending_size = 0; ///< the mapped space
    u64 last_tick = 0;
    u64 lap = 1;
    /// Map..Commit, Reserve and Touch (pass workers allocate concurrently).
    std::recursive_mutex mutex;
};

} // namespace VideoCore

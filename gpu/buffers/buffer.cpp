// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "buffers/buffer.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#include "vulkan/platform.h"
#include "vulkan/instance.h"
#include "shim/bb_env.h"
#include "render/scheduler.h"
#include "common/assert.h"
#include "common/alignment.h"
#include "bbport_toggles.h"
#include "bbport_guest_memory.h"

#include <vk_mem_alloc.h>
#include <boost/container/small_vector.hpp>

#include <utility>
#include <numeric>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <bit>
#include <array>
#include <algorithm>

namespace VideoCore {

namespace {

thread_local bool g_vram_only_mode = false;

struct PendingMapRange {
    const StreamBuffer* owner;
    u64 offset;
    u64 length;
};
thread_local boost::container::small_vector<PendingMapRange, 4> g_pending_maps;

[[nodiscard]] const char* MemoryTypeLabel(MemoryType kind) noexcept {
    switch (kind) {
    case MemoryType::DeviceLocal:
        return "DeviceLocal";
    case MemoryType::HostUncached:
        return "HostUncached";
    case MemoryType::HostCached:
        return "HostCached";
    case MemoryType::Stream:
        return "Stream";
    case MemoryType::Sparse:
        return "Sparse";
    }
    return "Invalid";
}

[[nodiscard]] u64 AlignSizeOrPow2(u64 value, u64 align) noexcept {
    if (align == 0ull) {
        return value;
    }
    return ((align & (align - 1ull)) == 0ull) ? Common::AlignUpPow2(value, align)
                                              : Common::AlignUp(value, align);
}

[[nodiscard]] VmaAllocationCreateInfo BuildVmaCreateInfo(MemoryType kind, bool has_bda,
                                                         u64 byte_size) {
    VmaAllocationCreateInfo ci{};
    ci.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
    if (kind != MemoryType::DeviceLocal) {
        ci.preferredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

    static const u64 bda_dedicated_cutoff = [] {
        const char* env = bb_env("BB_BDA_DEDICATED_MB");
        return (env && *env) ? (std::strtoull(env, nullptr, 10) << 20) : 0ull;
    }();
    if (has_bda && byte_size >= bda_dedicated_cutoff) {
        ci.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }

    if (kind == MemoryType::DeviceLocal) {
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (g_vram_only_mode) {
            ci.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        }
    } else if (kind == MemoryType::Stream) {
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        ci.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT |
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    } else if (kind == MemoryType::HostUncached) {
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        ci.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT |
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    } else if (kind == MemoryType::HostCached) {
        ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        ci.flags |=
            VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    } else {
        ci.usage = VMA_MEMORY_USAGE_UNKNOWN;
    }
    return ci;
}

[[nodiscard]] vk::Buffer BuildSparseArena(vk::Device device, VmaAllocator allocator,
                                          vk::BufferCreateInfo& ci) {
    ci.flags |=
        vk::BufferCreateFlagBits::eSparseResidency | vk::BufferCreateFlagBits::eSparseBinding;
    const vk::ExternalMemoryBufferCreateInfo ext_ci{.handleTypes = BbGuestMemory::HandleType()};
    ci.pNext = &ext_ci;
    const auto [res, buf] = device.createBuffer(ci);
    ci.pNext = nullptr;

    if (res != vk::Result::eSuccess) {
        std::printf("Guest memory: the arena cannot take exported memory (%s)\n",
                    vk::to_string(res).c_str());
        GuestMemoryUnusable("the sparse arena cannot take exported memory (BB_LAYER_MEMORY=0)");
    }

    const vk::MemoryRequirements mem_req = device.getBufferMemoryRequirements(buf);
    const VkPhysicalDeviceMemoryProperties* phys_props = nullptr;
    vmaGetMemoryProperties(allocator, &phys_props);
    for (u32 idx = 0; idx < phys_props->memoryTypeCount; ++idx) {
        const bool in_mask = ((mem_req.memoryTypeBits >> idx) & 1u) != 0u;
        const bool dev_local =
            (phys_props->memoryTypes[idx].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
        if (in_mask && dev_local) {
            return buf;
        }
    }
    device.destroyBuffer(buf);
    GuestMemoryUnusable("the sparse arena for guest memory cannot take VRAM (BB_LAYER_MEMORY=0)");
}

void ReportStreamDiagnostics(MemoryType kind, u64 ring_bytes, u64 piece_bytes, bool wrapped) {
    BbStats::stream_bytes.fetch_add(piece_bytes, std::memory_order_relaxed);
    BbStats::stream_copies.fetch_add(1, std::memory_order_relaxed);
    if (wrapped) {
        BbStats::stream_wraps.fetch_add(1, std::memory_order_relaxed);
    }

    static u64 call_counter = 0;
    if ((++call_counter & 0xFFFull) != 0ull) {
        return;
    }

    static auto last_tp = std::chrono::steady_clock::now();
    const auto now_tp = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(now_tp - last_tp).count();
    if (elapsed_s < 10.0) {
        return;
    }
    last_tp = now_tp;

    static u64 prev_bytes = 0, prev_copies = 0, prev_waits = 0, prev_wait_ns = 0, prev_wraps = 0,
               prev_frame = 0, prev_flat = 0, prev_tables = 0, prev_table_copies = 0;

    const u64 cur_bytes = BbStats::stream_bytes.load(std::memory_order_relaxed);
    const u64 cur_copies = BbStats::stream_copies.load(std::memory_order_relaxed);
    const u64 cur_waits = BbStats::stream_waits.load(std::memory_order_relaxed);
    const u64 cur_wait_ns = BbStats::stream_wait_ns.load(std::memory_order_relaxed);
    const u64 cur_wraps = BbStats::stream_wraps.load(std::memory_order_relaxed);
    const u64 cur_frame = BbStats::frame_number.load(std::memory_order_relaxed);
    const u64 frames = std::max<u64>(cur_frame - prev_frame, 1ull);
    const u64 cur_flat = BbStats::v2_flat_bytes.load(std::memory_order_relaxed);
    const u64 cur_tables = BbStats::v2_table_bytes.load(std::memory_order_relaxed);
    const u64 cur_table_copies = BbStats::v2_table_copies.load(std::memory_order_relaxed);

    const double mib_per_frame =
        static_cast<double>(cur_bytes - prev_bytes) / static_cast<double>(frames) / 1048576.0;
    const double avg_bytes =
        static_cast<double>(cur_bytes - prev_bytes) /
        static_cast<double>(std::max<u64>(cur_copies - prev_copies, 1ull));
    std::printf("Stream buffer %s (%llu MiB): %.2f MiB/frame in %.0f copies/frame "
                "(%.0f B), %llu laps, %llu waits (%.1f ms in %.1f s); "
                "v2 flat %.2f MiB/frame, tables %.2f MiB/frame in %.0f copies/frame\n",
                MemoryTypeLabel(kind), static_cast<unsigned long long>(ring_bytes >> 20),
                mib_per_frame, static_cast<double>(cur_copies - prev_copies) / frames, avg_bytes,
                static_cast<unsigned long long>(cur_wraps - prev_wraps),
                static_cast<unsigned long long>(cur_waits - prev_waits),
                static_cast<double>(cur_wait_ns - prev_wait_ns) / 1e6, elapsed_s,
                static_cast<double>(cur_flat - prev_flat) / frames / 1048576.0,
                static_cast<double>(cur_tables - prev_tables) / frames / 1048576.0,
                static_cast<double>(cur_table_copies - prev_table_copies) / frames);

    prev_bytes = cur_bytes;
    prev_copies = cur_copies;
    prev_waits = cur_waits;
    prev_wait_ns = cur_wait_ns;
    prev_wraps = cur_wraps;
    prev_frame = cur_frame;
    prev_flat = cur_flat;
    prev_tables = cur_tables;
    prev_table_copies = cur_table_copies;
}

void ConfigureSparseQueues(vk::BufferCreateInfo& ci, const std::array<u32, 2>& families,
                           const Vulkan::Instance& instance) noexcept {
    if (instance.GetReadbackQueue()) {
        ci.pQueueFamilyIndices = families.data();
        ci.queueFamilyIndexCount = static_cast<u32>(families.size());
        ci.sharingMode = vk::SharingMode::eConcurrent;
    } else {
        ci.sharingMode = vk::SharingMode::eExclusive;
    }
}

[[nodiscard]] u64 QueryBufferAddress(vk::Device dev, vk::Buffer buf) {
    vk::BufferDeviceAddressInfo bda_ci{};
    bda_ci.buffer = buf;
    const u64 addr = dev.getBufferAddress(bda_ci);
    ASSERT_MSG(addr != 0, "no device address");
    return addr;
}

} // namespace

VramOnlyScope::VramOnlyScope() : previous{g_vram_only_mode} {
    g_vram_only_mode = true;
}

VramOnlyScope::~VramOnlyScope() {
    g_vram_only_mode = previous;
}

BufferAllocation::BufferAllocation(vk::Device dev, VmaAllocator alloc)
    : device{dev}, allocator{alloc} {}

BufferAllocation::~BufferAllocation() {
    Destroy();
}

BufferAllocation::BufferAllocation(BufferAllocation&& rhs) noexcept {
    *this = std::move(rhs);
}

BufferAllocation& BufferAllocation::operator=(BufferAllocation&& rhs) noexcept {
    if (this == &rhs) {
        return *this;
    }
    Destroy();
    device = rhs.device;
    buffer = std::exchange(rhs.buffer, VK_NULL_HANDLE);
    allocator = std::exchange(rhs.allocator, VK_NULL_HANDLE);
    allocation = std::exchange(rhs.allocation, VK_NULL_HANDLE);
    bda_addr = std::exchange(rhs.bda_addr, 0ull);
    return *this;
}

void BufferAllocation::Destroy() {
    if (allocator != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE) {
        BbStats::VkMemTimer timer{BbStats::t_vk_free, BbStats::n_vk_free};
        vmaDestroyBuffer(allocator, buffer, allocation);
    } else if (device && buffer != VK_NULL_HANDLE) {
        device.destroyBuffer(buffer);
    }
    bda_addr = 0;
    allocation = VK_NULL_HANDLE;
    buffer = VK_NULL_HANDLE;
}

void BufferAllocation::Create(vk::BufferCreateInfo& create_info, MemoryType type,
                              VmaAllocationInfo* out_info) {
    const bool needs_bda =
        (create_info.usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) != vk::BufferUsageFlags{};
    if (type == MemoryType::Sparse) {
        buffer = BuildSparseArena(device, allocator, create_info);
        if (needs_bda) {
            bda_addr = QueryBufferAddress(device, buffer);
        }
        return;
    }

    const VmaAllocationCreateInfo vma_ci = BuildVmaCreateInfo(type, needs_bda, create_info.size);
    const VkBufferCreateInfo raw_desc = create_info;
    VkBuffer raw_buf = VK_NULL_HANDLE;
    const VkResult status = [&] {
        BbStats::VkMemTimer timer{BbStats::t_vk_alloc, BbStats::n_vk_alloc};
        return vmaCreateBuffer(allocator, &raw_desc, &vma_ci, &raw_buf, &allocation, out_info);
    }();
    if (status != VK_SUCCESS && g_vram_only_mode) {
        allocation = VK_NULL_HANDLE;
        return;
    }
    ASSERT_MSG(status == VK_SUCCESS, "buffer allocation: {}", vk::to_string(vk::Result{status}));
    buffer = raw_buf;
    if (needs_bda) {
        bda_addr = QueryBufferAddress(device, buffer);
    }
}

Buffer::Buffer(const Vulkan::Instance& instance, VAddr cpu_addr_, u64 size_bytes_,
               MemoryType type, std::string_view debug_name)
    : cpu_addr{cpu_addr_},
      size_bytes{size_bytes_},
      mem_type{type},
      buffer{instance.GetDevice(), instance.GetAllocator()} {
    vk::BufferCreateInfo buf_ci{};
    buf_ci.usage = AllFlags;
    buf_ci.size = size_bytes;
    const std::array<u32, 2> queue_families = {instance.GetGraphicsQueueFamilyIndex(),
                                               instance.GetReadbackQueueFamilyIndex()};
    if (type == MemoryType::Sparse) {
        ConfigureSparseQueues(buf_ci, queue_families, instance);
    } else {
        buf_ci.sharingMode = vk::SharingMode::eExclusive;
    }

    VmaAllocationInfo vma_info{};
    buffer.Create(buf_ci, type, &vma_info);
    if (!buffer.buffer) {
        return;
    }

    const vk::Device dev = instance.GetDevice();
    if (debug_name.empty()) {
        Vulkan::SetObjectName(dev, Handle(), "Buffer {:#x}:{:#x}", cpu_addr, size_bytes);
    } else {
        Vulkan::SetObjectName(dev, Handle(), debug_name);
    }

    if (type != MemoryType::Sparse) {
        VkMemoryPropertyFlags mem_flags{};
        vmaGetAllocationMemoryProperties(instance.GetAllocator(), buffer.allocation, &mem_flags);
        if (vma_info.pMappedData != nullptr) {
            mapped_data = std::span<u8>{static_cast<u8*>(vma_info.pMappedData), size_bytes};
        }
        is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
        is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u;
        if (size_bytes >= (16ull << 20)) {
            std::printf("Buffer: %.*s %llu MiB, %s\n", static_cast<int>(debug_name.size()),
                        debug_name.data(), static_cast<unsigned long long>(size_bytes >> 20),
                        (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "VRAM"
                                                                          : "system memory");
        }
    }
}

Buffer::Buffer(const Vulkan::Instance& instance, u64 size_bytes_, vk::DeviceMemory memory,
               std::string_view debug_name)
    : size_bytes{size_bytes_},
      mem_type{MemoryType::HostCached},
      buffer{instance.GetDevice(), instance.GetAllocator()} {
    vk::ExternalMemoryBufferCreateInfo ext_ci{};
    ext_ci.handleTypes = BbGuestMemory::HandleType();

    const bool use_layer = BbGuestMemory::LayerMemory();
    vk::BufferUsageFlags usage =
        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eUniformBuffer |
        vk::BufferUsageFlagBits::eUniformTexelBuffer | vk::BufferUsageFlagBits::eStorageTexelBuffer;
    if (use_layer) {
        usage |= vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eIndexBuffer |
                 vk::BufferUsageFlagBits::eIndirectBuffer |
                 vk::BufferUsageFlagBits::eShaderDeviceAddress;
    }

    vk::BufferCreateInfo buf_ci{};
    buf_ci.sharingMode = vk::SharingMode::eExclusive;
    buf_ci.usage = usage;
    buf_ci.size = size_bytes;
    buf_ci.pNext = &ext_ci;

    const vk::Device dev = instance.GetDevice();
    buffer.buffer = Vulkan::Check(dev.createBuffer(buf_ci));
    const vk::Result bind_res = dev.bindBufferMemory(buffer.buffer, memory, 0ull);
    ASSERT_MSG(bind_res == vk::Result::eSuccess, "binding a guest memory chunk: {}",
               vk::to_string(bind_res));
    if (use_layer) {
        buffer.bda_addr = QueryBufferAddress(dev, buffer.buffer);
    }
    Vulkan::SetObjectName(dev, Handle(), debug_name);
    is_coherent = true;
    is_host_cached = true;
}

void DrainHostWriteCombine() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

void Buffer::Flush(u64 offset, u64 size) {
    if (mapped_data.empty()) {
        return;
    }
    if (!is_coherent) {
        vmaFlushAllocation(buffer.allocator, buffer.allocation, offset, size);
    } else if (NeedsWriteCombineDrain(true, is_coherent, is_host_cached)) {
        // ReBAR / HostUncached allocations are HOST_COHERENT without HOST_CACHED (x86 USWC):
        // normal stores and mutex releases do not drain WC fill buffers before another thread
        // calls vkQueueSubmit2 or before the GPU reads the slot over PCIe/VRAM.
        DrainHostWriteCombine();
    }
}

void Buffer::Invalidate(u64 offset, u64 size) {
    if (!mapped_data.empty() && !is_coherent) {
        vmaInvalidateAllocation(buffer.allocator, buffer.allocation, offset, size);
    }
}

StreamBuffer::StreamBuffer(const Vulkan::Instance& instance, Vulkan::Scheduler& sched,
                           MemoryType type, u64 size)
    : Buffer{instance, 0ull, size, type},
      scheduler{sched},
      atom_size{instance.NonCoherentAtomSize()},
      section_bytes{std::max<u64>((size + Sections - 1ull) / Sections, 1ull)} {
    section_shift = std::has_single_bit(section_bytes)
                        ? static_cast<u8>(std::countr_zero(section_bytes))
                        : static_cast<u8>(0xFFu);
    Vulkan::SetObjectName(instance.GetDevice(), Handle(), "StreamBuffer({}):{:#x}",
                          MemoryTypeLabel(type), size);
}

bool StreamBuffer::Prepare(u64 size, u64 alignment, bool allow_wait) {
    if (!is_coherent && !mapped_data.empty()) {
        alignment = (alignment != 0ull) ? std::lcm(atom_size, alignment) : atom_size;
        size = AlignSizeOrPow2(size, atom_size);
    }
    if (size > size_bytes) {
        return false;
    }

    u64 start = AlignSizeOrPow2(cursor, alignment);
    const bool need_wrap = (start + size) > size_bytes;
    if (need_wrap) {
        start = 0ull;
    }

    static const bool stats_enabled = bb_env_on("BB_STREAM_STATS");
    const u32 win_lo = need_wrap ? 0u : claimed;
    u32 win_hi = 0u;
    bool touched_sections = false;
    if (size != 0ull && win_lo < Sections && (start + size) > (u64{win_lo} * section_bytes)) {
        touched_sections = true;
        win_hi = SectionOf(start + size - 1ull);
        for (u32 s = win_lo; s <= win_hi && s < Sections; ++s) {
            const u64 tick = section_ticks[s];
            if (tick == 0ull || scheduler.IsFree(tick)) {
                continue;
            }
            if (!allow_wait) {
                return false;
            }
            if (!stats_enabled) {
                scheduler.Wait(tick);
            } else {
                BbStats::stream_waits.fetch_add(1, std::memory_order_relaxed);
                BbStats::WaitTimer wait_timer{BbStats::stream_wait_ns};
                scheduler.Wait(tick);
            }
        }
    }

    if (stats_enabled) {
        ReportStreamDiagnostics(mem_type, size_bytes, size, need_wrap);
    }

    if (need_wrap) {
        claimed = 0u;
        ++lap;
    }
    if (touched_sections) {
        claimed = std::max<u32>(claimed, std::min<u32>(win_hi + 1u, Sections));
    }
    pending_size = size;
    pending_offset = start;
    return true;
}

void StreamBuffer::Advance() {
    const u64 now_tick = scheduler.CurrentTick();
    last_tick = now_tick;
    if (pending_size != 0ull) {
        const u32 lo = SectionOf(pending_offset);
        const u32 hi = SectionOf(pending_offset + pending_size - 1ull);
        for (u32 s = lo; s <= hi && s < Sections; ++s) {
            section_ticks[s] = now_tick;
        }
    }
    cursor = pending_offset + pending_size;
}

std::pair<u8*, u64> StreamBuffer::Map(u64 size, u64 alignment, bool allow_wait) {
    u64 slot_off = 0ull;
    u64 slot_len = 0ull;
    {
        std::scoped_lock lk{mutex};
        if (!Prepare(size, alignment, allow_wait)) {
            return {nullptr, 0ull};
        }
        slot_len = pending_size;
        slot_off = pending_offset;
        Advance();
    }
    g_pending_maps.push_back(PendingMapRange{this, slot_off, slot_len});
    return {mapped_data.empty() ? nullptr : (mapped_data.data() + slot_off), slot_off};
}

void StreamBuffer::Commit() {
    for (auto it = g_pending_maps.rbegin(); it != g_pending_maps.rend(); ++it) {
        if (it->owner != this) {
            continue;
        }
        const u64 off = it->offset;
        const u64 len = it->length;
        g_pending_maps.erase(std::next(it).base());
        if (mem_type == MemoryType::HostCached) {
            Invalidate(off, len);
        } else {
            Flush(off, len);
        }
        return;
    }
}

std::optional<u64> StreamBuffer::Reserve(u64 size, u64 alignment, bool allow_wait) {
    std::scoped_lock lk{mutex};
    if (!Prepare(size, alignment, allow_wait)) {
        return std::nullopt;
    }
    const u64 slot_off = pending_offset;
    Advance();
    return slot_off;
}

} // namespace VideoCore

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: thin C++ adapter delegating VMA/Vulkan buffer & stream ring management to
// `bine-sdk/include/bine/gpu_resources_abi.h` with zero direct VMA or `bine` C++ includes.
#include "buffers/buffer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

#include "bbport_guest_memory.h"
#include "bbport_toggles.h"
#include "common/assert.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

thread_local bool g_vram_only_mode = false;

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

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

[[nodiscard]] u64 BdaDedicatedThresholdBytes() {
    static const u64 cutoff = [] {
        const char* env = bb_env("BB_BDA_DEDICATED_MB");
        return (env && *env) ? (std::strtoull(env, nullptr, 10) << 20) : 0ull;
    }();
    return cutoff;
}

void RecordStreamStats(MemoryType kind, u64 ring_bytes, u64 piece_bytes,
                       const BineGpuStreamMapResult& res) {
    if (res.waited != 0u) {
        BbStats::stream_waits.fetch_add(res.waited, std::memory_order_relaxed);
        BbStats::stream_wait_ns.fetch_add(res.wait_ns, std::memory_order_relaxed);
    }
    static const bool stats_enabled = bb_env_on("BB_STREAM_STATS");
    if (!stats_enabled) {
        return;
    }
    BbStats::stream_bytes.fetch_add(piece_bytes, std::memory_order_relaxed);
    BbStats::stream_copies.fetch_add(1, std::memory_order_relaxed);
    if (res.wrapped != 0u) {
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
               prev_frame = 0;
    const u64 cur_bytes = BbStats::stream_bytes.load(std::memory_order_relaxed);
    const u64 cur_copies = BbStats::stream_copies.load(std::memory_order_relaxed);
    const u64 cur_waits = BbStats::stream_waits.load(std::memory_order_relaxed);
    const u64 cur_wait_ns = BbStats::stream_wait_ns.load(std::memory_order_relaxed);
    const u64 cur_wraps = BbStats::stream_wraps.load(std::memory_order_relaxed);
    const u64 cur_frame = BbStats::frame_number.load(std::memory_order_relaxed);
    const u64 frames = std::max<u64>(cur_frame - prev_frame, 1ull);

    std::printf("Stream buffer %s (%llu MiB): %.2f MiB/frame in %.0f copies/frame, %llu laps, "
                "%llu waits (%.1f ms in %.1f s)\n",
                MemoryTypeLabel(kind), static_cast<unsigned long long>(ring_bytes >> 20),
                static_cast<double>(cur_bytes - prev_bytes) / static_cast<double>(frames) /
                    1048576.0,
                static_cast<double>(cur_copies - prev_copies) / static_cast<double>(frames),
                static_cast<unsigned long long>(cur_wraps - prev_wraps),
                static_cast<unsigned long long>(cur_waits - prev_waits),
                static_cast<double>(cur_wait_ns - prev_wait_ns) / 1e6, elapsed_s);

    prev_bytes = cur_bytes;
    prev_copies = cur_copies;
    prev_waits = cur_waits;
    prev_wait_ns = cur_wait_ns;
    prev_wraps = cur_wraps;
    prev_frame = cur_frame;
}

} // namespace

VramOnlyScope::VramOnlyScope() : previous{g_vram_only_mode} {
    g_vram_only_mode = true;
}

VramOnlyScope::~VramOnlyScope() {
    g_vram_only_mode = previous;
}

void DrainHostWriteCombine() noexcept {
    if (const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
        bine_gpu_resources_api_usable(api) != 0) {
        api->drain_host_write_combine();
    }
}

void Buffer::SyncFromAbiState(const BineGpuBufferState& st) noexcept {
    buffer.buffer = vk::Buffer{static_cast<VkBuffer>(st.vk_buffer)};
    buffer.bda_addr = st.device_address;
    cpu_addr = st.cpu_addr;
    size_bytes = static_cast<size_t>(st.size_bytes);
    alloc_bytes = st.alloc_bytes;
    mem_type = static_cast<MemoryType>(st.memory_type);
    is_coherent = (st.is_coherent != 0u);
    is_host_cached = (st.is_host_cached != 0u);
    mapped_data = (st.mapped_data != nullptr && st.valid != 0u)
                      ? std::span<u8>{st.mapped_data, static_cast<size_t>(st.size_bytes)}
                      : std::span<u8>{};
}

Buffer::Buffer(const BineGpuBufferState& borrowed_state) noexcept {
    SyncFromAbiState(borrowed_state);
}

Buffer::Buffer(const Vulkan::Instance& instance, VAddr cpu_addr_, u64 size_bytes_, MemoryType type,
               std::string_view debug_name)
    : cpu_addr{cpu_addr_},
      size_bytes{static_cast<size_t>(size_bytes_)},
      mem_type{type},
      api_{RequireResourcesApi()} {
    BineGpuBufferConfig cfg{};
    bine_gpu_buffer_config_init(&cfg);
    cfg.cpu_addr = cpu_addr_;
    cfg.size_bytes = size_bytes_;
    cfg.bda_dedicated_threshold = BdaDedicatedThresholdBytes();
    cfg.memory_type = static_cast<uint32_t>(type);
    cfg.usage_flags = static_cast<uint32_t>(static_cast<VkBufferUsageFlags>(AllFlags));
    cfg.vram_only = (type == MemoryType::DeviceLocal && g_vram_only_mode) ? 1u : 0u;
    if (type == MemoryType::Sparse) {
        cfg.external_handle_types = static_cast<uint32_t>(
            static_cast<VkExternalMemoryHandleTypeFlags>(BbGuestMemory::HandleType()));
    }
    const std::string owned_name{debug_name};
    cfg.debug_name = owned_name.empty() ? nullptr : owned_name.c_str();

    BineGpuBufferState st{};
    bine_gpu_buffer_state_init(&st);
    BbStats::VkMemTimer timer{BbStats::t_vk_alloc, BbStats::n_vk_alloc};
    const int32_t rc = api_->buffer_create(instance.AbiHandle(), &cfg, &abi_handle_, &st);
    if (type == MemoryType::Sparse && (rc != 0 || st.valid == 0u)) {
        if (abi_handle_ != nullptr) {
            api_->buffer_destroy(abi_handle_);
            abi_handle_ = nullptr;
        }
        GuestMemoryUnusable("the sparse arena cannot take exported VRAM (BB_LAYER_MEMORY=0)");
    }
    if (rc != 0 || st.valid == 0u) {
        if (abi_handle_ != nullptr) {
            api_->buffer_destroy(abi_handle_);
            abi_handle_ = nullptr;
        }
        if (g_vram_only_mode) {
            return;
        }
        ASSERT_MSG(false, "buffer allocation failed ({})", rc);
    }
    SyncFromAbiState(st);
    if (type != MemoryType::Sparse && size_bytes >= (16ull << 20)) {
        std::printf("Buffer: %.*s %llu MiB, %s\n", static_cast<int>(debug_name.size()),
                    debug_name.data(), static_cast<unsigned long long>(size_bytes >> 20),
                    st.is_device_local != 0u ? "VRAM" : "system memory");
    }
}

Buffer::Buffer(const Vulkan::Instance& instance, u64 size_bytes_, vk::DeviceMemory memory,
               std::string_view debug_name)
    : size_bytes{static_cast<size_t>(size_bytes_)},
      mem_type{MemoryType::HostCached},
      api_{RequireResourcesApi()} {
    BineGpuExternalBufferConfig cfg{};
    bine_gpu_external_buffer_config_init(&cfg);
    cfg.size_bytes = size_bytes_;
    cfg.memory = static_cast<BineGpuVkDeviceMemory>(static_cast<VkDeviceMemory>(memory));
    cfg.external_handle_types = static_cast<uint32_t>(
        static_cast<VkExternalMemoryHandleTypeFlags>(BbGuestMemory::HandleType()));
    cfg.enable_bda_and_geometry_usages = BbGuestMemory::LayerMemory() ? 1u : 0u;
    const std::string owned_name{debug_name};
    cfg.debug_name = owned_name.empty() ? nullptr : owned_name.c_str();

    BineGpuBufferState st{};
    bine_gpu_buffer_state_init(&st);
    const int32_t rc =
        api_->buffer_create_external(instance.AbiHandle(), &cfg, &abi_handle_, &st);
    ASSERT_MSG(rc == 0 && st.valid != 0u, "binding a guest memory chunk failed ({})", rc);
    SyncFromAbiState(st);
}

Buffer::~Buffer() {
    if (api_ != nullptr && abi_handle_ != nullptr) {
        BbStats::VkMemTimer timer{BbStats::t_vk_free, BbStats::n_vk_free};
        api_->buffer_destroy(abi_handle_);
        abi_handle_ = nullptr;
    }
}

Buffer::Buffer(Buffer&& other) noexcept
    : mapped_data{std::exchange(other.mapped_data, {})},
      is_coherent{other.is_coherent},
      is_host_cached{other.is_host_cached},
      cpu_addr{other.cpu_addr},
      size_bytes{std::exchange(other.size_bytes, 0)},
      mem_type{other.mem_type},
      is_arena{other.is_arena},
      is_chunk_buffer{other.is_chunk_buffer},
      alloc_bytes{std::exchange(other.alloc_bytes, 0)},
      buffer{std::exchange(other.buffer, {})},
      api_{other.api_},
      abi_handle_{std::exchange(other.abi_handle_, nullptr)} {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (api_ != nullptr && abi_handle_ != nullptr) {
        BbStats::VkMemTimer timer{BbStats::t_vk_free, BbStats::n_vk_free};
        api_->buffer_destroy(abi_handle_);
    }
    mapped_data = std::exchange(other.mapped_data, {});
    is_coherent = other.is_coherent;
    is_host_cached = other.is_host_cached;
    cpu_addr = other.cpu_addr;
    size_bytes = std::exchange(other.size_bytes, 0);
    mem_type = other.mem_type;
    is_arena = other.is_arena;
    is_chunk_buffer = other.is_chunk_buffer;
    alloc_bytes = std::exchange(other.alloc_bytes, 0);
    buffer = std::exchange(other.buffer, {});
    api_ = other.api_;
    abi_handle_ = std::exchange(other.abi_handle_, nullptr);
    return *this;
}

void Buffer::Flush(u64 offset, u64 size) {
    if (mapped_data.empty()) {
        return;
    }
    if (!is_coherent) {
        if (api_ != nullptr && abi_handle_ != nullptr) {
            api_->buffer_flush(abi_handle_, offset, size);
        }
    } else if (NeedsWriteCombineDrain(true, is_coherent, is_host_cached)) {
        DrainHostWriteCombine();
    }
}

void Buffer::Invalidate(u64 offset, u64 size) {
    if (!mapped_data.empty() && !is_coherent && api_ != nullptr && abi_handle_ != nullptr) {
        api_->buffer_invalidate(abi_handle_, offset, size);
    }
}

/* --- StreamBuffer ----------------------------------------------------------------------------- */

StreamBuffer::StreamBuffer(const Vulkan::Instance& instance, Vulkan::Scheduler& sched,
                           MemoryType type, u64 size)
    : Buffer{BineGpuBufferState{}} {
    api_ = RequireResourcesApi();
    BineGpuStreamBufferConfig cfg{};
    bine_gpu_stream_buffer_config_init(&cfg);
    cfg.size_bytes = size;
    cfg.memory_type = static_cast<uint32_t>(type);
    cfg.tick_ops.user_data = &sched;
    cfg.tick_ops.current_tick = [](void* u) -> uint64_t {
        return static_cast<Vulkan::Scheduler*>(u)->CurrentTick();
    };
    cfg.tick_ops.is_completed = [](void* u, uint64_t tick) -> int32_t {
        return static_cast<Vulkan::Scheduler*>(u)->IsFree(tick) ? 1 : 0;
    };
    cfg.tick_ops.wait_tick = [](void* u, uint64_t tick) {
        static_cast<Vulkan::Scheduler*>(u)->Wait(tick);
    };

    BineGpuBufferState st{};
    bine_gpu_buffer_state_init(&st);
    const int32_t rc =
        api_->stream_buffer_create(instance.AbiHandle(), &cfg, &stream_handle_, &st);
    ASSERT_MSG(rc == 0 && stream_handle_ != nullptr && st.valid != 0u,
               "stream_buffer_create failed ({})", rc);
    SyncFromAbiState(st);
}

StreamBuffer::~StreamBuffer() {
    if (api_ != nullptr && stream_handle_ != nullptr) {
        api_->stream_buffer_destroy(stream_handle_);
        stream_handle_ = nullptr;
    }
}

std::pair<u8*, u64> StreamBuffer::Map(u64 size, u64 alignment, bool allow_wait) {
    BineGpuStreamMapResult res{};
    bine_gpu_stream_map_result_init(&res);
    if (api_->stream_buffer_map(stream_handle_, size, alignment, allow_wait ? 1 : 0, &res) != 0) {
        return {nullptr, 0ull};
    }
    cached_last_tick_ = res.last_tick;
    cached_lap_ = res.lap;
    RecordStreamStats(mem_type, size_bytes, size, res);
    return {res.mapped, res.offset};
}

void StreamBuffer::Commit() {
    api_->stream_buffer_commit(stream_handle_);
}

std::optional<u64> StreamBuffer::Reserve(u64 size, u64 alignment, bool allow_wait) {
    BineGpuStreamMapResult res{};
    bine_gpu_stream_map_result_init(&res);
    if (api_->stream_buffer_reserve(stream_handle_, size, alignment, allow_wait ? 1 : 0, &res) !=
        0) {
        return std::nullopt;
    }
    cached_last_tick_ = res.last_tick;
    cached_lap_ = res.lap;
    RecordStreamStats(mem_type, size_bytes, size, res);
    return res.offset;
}

void StreamBuffer::Flush(u64 offset, u64 size) {
    if (mapped_data.empty()) {
        return;
    }
    if (!is_coherent) {
        if (api_ != nullptr && stream_handle_ != nullptr && api_->stream_buffer_flush != nullptr) {
            api_->stream_buffer_flush(stream_handle_, offset, size);
        }
    } else if (NeedsWriteCombineDrain(true, is_coherent, is_host_cached)) {
        DrainHostWriteCombine();
    }
}

void StreamBuffer::Invalidate(u64 offset, u64 size) {
    if (!mapped_data.empty() && !is_coherent && api_ != nullptr && stream_handle_ != nullptr &&
        api_->stream_buffer_invalidate != nullptr) {
        api_->stream_buffer_invalidate(stream_handle_, offset, size);
    }
}

u64 StreamBuffer::LastTick() const noexcept {
    u64 tick = cached_last_tick_;
    if (api_ != nullptr && stream_handle_ != nullptr) {
        api_->stream_buffer_get_cursors(stream_handle_, &tick, nullptr);
    }
    return tick;
}

u64 StreamBuffer::Lap() const noexcept {
    u64 lap = cached_lap_;
    if (api_ != nullptr && stream_handle_ != nullptr) {
        api_->stream_buffer_get_cursors(stream_handle_, nullptr, &lap);
    }
    return lap;
}

bool StreamBuffer::Touch(u64 offset, u64 size, u64 expected_lap, u64 tick) noexcept {
    if (api_ == nullptr || stream_handle_ == nullptr) {
        return false;
    }
    const bool ok =
        api_->stream_buffer_touch(stream_handle_, offset, size, expected_lap, tick) != 0;
    if (ok) {
        cached_last_tick_ = std::max(cached_last_tick_, tick);
    }
    return ok;
}

} // namespace VideoCore

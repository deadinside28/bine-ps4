// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
// Wave 5 Task 2 unit & concurrency stress test suite (GPU-less):
//   1. TargetViewDirectory functional checks, RADV CanMergeSuspendResumeTarget (cb_mip base_mip == 0
//      check), InvalidateAddress / InvalidateRange / Clear / Epoch, and 1-writer + 4-reader
//      seqlock stress verifying zero torn reads.
//   2. WorkerInlineOpsState::RecordInlineEop + FlushPendingWbiWrites: AMD vkCmdWriteBufferMarker2AMD
//      inline emission (32-bit & 64-bit high-word-first ordering), non-AMD pending_wbi_writes
//      coalescing, and cpu_visible_eops population on trigger_int = true / false.
//   3. WorkerInlineOpsState::ClassifyDma + 8-slot WAW/RAW tracked_copies[8] ring: HoistToPrologue,
//      active RT/DB RAW/WAW, pass_read_ranges WAR, DMA-to-DMA WAW/RAW ordering preservation, and
//      GDS / zero-byte / invalid-address FallbackToCp.
//   4. Runtime environment flags BB_TARGET_VIEW_DIR, BB_WORKER_INLINE_EOP, BB_WORKER_DMA_HOIST.

#include "render/target_view_directory.h"
#include "render/worker_inline_ops.h"
#include "shim/bb_env.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace {

using namespace Vulkan::Wave5;

struct ScopedEnvVar {
    const char* name;
    bool had_old = false;
    char old_buf[64]{};

    ScopedEnvVar(const char* var_name, const char* value) : name{var_name} {
        if (const char* prev = std::getenv(var_name)) {
            had_old = true;
            std::snprintf(old_buf, sizeof(old_buf), "%s", prev);
        }
        apply(value);
    }

    ~ScopedEnvVar() {
        apply(had_old ? old_buf : nullptr);
    }

    static void set(const char* var_name, const char* value) {
#ifndef _WIN32
        if (value) {
            ::setenv(var_name, value, 1);
        } else {
            ::unsetenv(var_name);
        }
#else
        _putenv_s(var_name, value ? value : "");
#endif
        bb_env_invalidate_cache();
    }

    void apply(const char* value) const {
        set(name, value);
    }
};

[[nodiscard]] vk::Image FakeImage(u64 tag) noexcept {
    return vk::Image{std::bit_cast<VkImage>(tag)};
}

[[nodiscard]] vk::ImageView FakeImageView(u64 tag) noexcept {
    return vk::ImageView{std::bit_cast<VkImageView>(tag)};
}

[[nodiscard]] vk::Buffer FakeBuffer(u64 tag) noexcept {
    return vk::Buffer{std::bit_cast<VkBuffer>(tag)};
}

[[nodiscard]] vk::CommandBuffer FakeCmdBuf(std::uintptr_t tag) noexcept {
    return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(tag)};
}

[[nodiscard]] DmaOpDesc MakeCopyOp(u64 dst, u64 src, u32 bytes, bool dst_gds = false,
                                   bool src_gds = false) noexcept {
    DmaOpDesc op{};
    op.dst_addr = dst;
    op.src_addr = src;
    op.num_bytes = bytes;
    op.is_fill = false;
    op.fill_value = 0;
    op.dst_gds = dst_gds;
    op.src_gds = src_gds;
    return op;
}

[[nodiscard]] DmaOpDesc MakeFillOp(u64 dst, u32 bytes, u32 fill_val,
                                   bool dst_gds = false) noexcept {
    DmaOpDesc op{};
    op.dst_addr = dst;
    op.src_addr = 0;
    op.num_bytes = bytes;
    op.is_fill = true;
    op.fill_value = fill_val;
    op.dst_gds = dst_gds;
    op.src_gds = false;
    return op;
}

// ---------------------------------------------------------------------------
// 1. TargetViewDirectory functional + CanMergeSuspendResumeTarget + MT stress
// ---------------------------------------------------------------------------

void TestTargetViewDirectoryFunctional() {
    auto dir = std::make_unique<TargetViewDirectory>();
    assert(dir->Epoch() == 0);

    // RADV cb_mip workaround: CanMergeSuspendResumeTarget requires base_mip_level == 0 && image_view.
    {
        TargetViewEntry mip0{};
        mip0.guest_addr = 0x100000000ull;
        mip0.guest_size = 0x400000ull;
        mip0.image = FakeImage(0x11);
        mip0.image_view = FakeImageView(0x22);
        mip0.format = vk::Format::eR8G8B8A8Unorm;
        mip0.width = 1920;
        mip0.height = 1080;
        mip0.base_mip_level = 0;
        assert(CanMergeSuspendResumeTarget(mip0));

        TargetViewEntry mip1 = mip0;
        mip1.base_mip_level = 1;
        assert(!CanMergeSuspendResumeTarget(mip1));

        TargetViewEntry null_view = mip0;
        null_view.image_view = vk::ImageView{};
        assert(!CanMergeSuspendResumeTarget(null_view));
    }

    // Publish color & depth targets, including multiple views (UNORM vs SRGB, mip0 vs mip1)
    const TargetViewEntry color_unorm{
        .guest_addr = 0x200000000ull,
        .guest_size = 0x7E9000ull,
        .image = FakeImage(0xA001),
        .image_view = FakeImageView(0xB001),
        .format = vk::Format::eR8G8B8A8Unorm,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
        .generation = 101,
    };
    const TargetViewEntry color_srgb{
        .guest_addr = 0x200000000ull,
        .guest_size = 0x7E9000ull,
        .image = FakeImage(0xA001),
        .image_view = FakeImageView(0xB002),
        .format = vk::Format::eR8G8B8A8Srgb,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
        .generation = 102,
    };
    const TargetViewEntry depth_d32s8{
        .guest_addr = 0x300000000ull,
        .guest_size = 0x800000ull,
        .image = FakeImage(0xA003),
        .image_view = FakeImageView(0xB003),
        .format = vk::Format::eD32SfloatS8Uint,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 2,
        .layer_count = 4,
        .is_depth = true,
        .has_stencil = true,
        .generation = 0, // auto-stamped from epoch
    };

    dir->Publish(color_unorm);
    const u64 ep1 = dir->Epoch();
    assert(ep1 >= 1);
    dir->Publish(color_srgb);
    dir->Publish(depth_d32s8);
    assert(dir->Epoch() > ep1);

    TargetViewEntry out{};
    assert(dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1920, 1080, false, out));
    assert(out.image == FakeImage(0xA001));
    assert(out.image_view == FakeImageView(0xB001));
    assert(out.guest_size == 0x7E9000ull);
    assert(out.generation == 101);
    assert(CanMergeSuspendResumeTarget(out));

    assert(dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Srgb, 1920, 1080, false, out));
    assert(out.image_view == FakeImageView(0xB002));
    assert(out.generation == 102);

    assert(dir->Lookup(0x300000000ull, vk::Format::eD32SfloatS8Uint, 1920, 1080, true, out));
    assert(out.image == FakeImage(0xA003));
    assert(out.image_view == FakeImageView(0xB003));
    assert(out.base_array_layer == 2);
    assert(out.layer_count == 4);
    assert(out.is_depth);
    assert(out.has_stencil);
    assert(out.generation >= 3);

    // Exact mismatch checks: wrong format, dimensions, depth flag, or zero address
    assert(!dir->Lookup(0x200000000ull, vk::Format::eR16G16B16A16Sfloat, 1920, 1080, false, out));
    assert(!dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1280, 720, false, out));
    assert(!dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1920, 1080, true, out));
    assert(!dir->Lookup(0x300000000ull, vk::Format::eD32SfloatS8Uint, 1920, 1080, false, out));
    assert(!dir->Lookup(0ull, vk::Format::eR8G8B8A8Unorm, 1920, 1080, false, out));

    // InvalidateAddress removes both UNORM and SRGB views at 0x200000000, leaving depth intact
    const u64 ep_before_inv = dir->Epoch();
    dir->InvalidateAddress(0x200000000ull);
    assert(dir->Epoch() > ep_before_inv);
    assert(!dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1920, 1080, false, out));
    assert(!dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Srgb, 1920, 1080, false, out));
    assert(dir->Lookup(0x300000000ull, vk::Format::eD32SfloatS8Uint, 1920, 1080, true, out));

    // Re-publish color + mip1 subresource inside parent range, test boundary-exact InvalidateRange
    dir->Publish(color_unorm);
    TargetViewEntry color_mip1 = color_unorm;
    color_mip1.guest_addr = 0x200600000ull;
    color_mip1.guest_size = 0x1E0000ull;
    color_mip1.image_view = FakeImageView(0xB011);
    color_mip1.width = 960;
    color_mip1.height = 540;
    color_mip1.base_mip_level = 1;
    dir->Publish(color_mip1);

    assert(dir->Lookup(0x200600000ull, vk::Format::eR8G8B8A8Unorm, 960, 540, false, out));
    assert(!CanMergeSuspendResumeTarget(out));

    // Adjacent non-overlapping ranges before [0x1FF000000, 0x200000000) and after [0x2007E9000, ...)
    dir->InvalidateRange(0x1FF000000ull, 0x200000000ull);
    dir->InvalidateRange(0x2007E9000ull, 0x201000000ull);
    assert(dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1920, 1080, false, out));
    assert(dir->Lookup(0x200600000ull, vk::Format::eR8G8B8A8Unorm, 960, 540, false, out));

    // Parent image range invalidation drops both mip0 and mip1, leaving 0x300000000 intact
    dir->InvalidateRange(0x200000000ull, 0x2007E9000ull);
    assert(!dir->Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1920, 1080, false, out));
    assert(!dir->Lookup(0x200600000ull, vk::Format::eR8G8B8A8Unorm, 960, 540, false, out));
    assert(dir->Lookup(0x300000000ull, vk::Format::eD32SfloatS8Uint, 1920, 1080, true, out));

    // 8-way set overflow / round-robin eviction test (>8 distinct formats/sizes at one address)
    for (u32 i = 0; i < 12; ++i) {
        TargetViewEntry v = color_unorm;
        v.guest_addr = 0x250000000ull;
        v.width = 256u + i * 32u;
        v.height = 256u + i * 32u;
        v.image_view = FakeImageView(0xD000ull + i);
        v.generation = 500ull + i;
        dir->Publish(v);
    }
    // Latest 8 views [4..11] must all reside in the 8-way set
    for (u32 i = 4; i < 12; ++i) {
        assert(dir->Lookup(0x250000000ull, vk::Format::eR8G8B8A8Unorm, 256u + i * 32u,
                           256u + i * 32u, false, out));
        assert(out.image_view == FakeImageView(0xD000ull + i));
        assert(out.generation == 500ull + i);
    }

    // Clear() wipes everything; GlobalTargetViewDirectory() singleton smoke test
    dir->Clear();
    assert(!dir->Lookup(0x300000000ull, vk::Format::eD32SfloatS8Uint, 1920, 1080, true, out));

    GlobalTargetViewDirectory().Clear();
    GlobalTargetViewDirectory().Publish(color_unorm);
    assert(GlobalTargetViewDirectory().Lookup(0x200000000ull, vk::Format::eR8G8B8A8Unorm, 1920,
                                              1080, false, out));
    GlobalTargetViewDirectory().Clear();
}

void TestTargetViewDirectoryMultithreadedStress() {
    auto dir = std::make_unique<TargetViewDirectory>();

    // 32 hot addresses; each publication writes a self-consistent tuple tied to `ver` so ANY torn
    // read across seqlock words immediately breaks the algebraic relationship!
    constexpr u32 kHotCount = 32;
    constexpr u32 kWriterIters = 15000;
    constexpr u32 kNumReaders = 4;

    const auto addr_for = [](u32 idx) noexcept -> u64 {
        return 0x400000000ull + static_cast<u64>(idx) * 0x100000ull;
    };

    std::atomic<bool> start{false};
    std::atomic<bool> done{false};
    std::atomic<u64> total_hits{0};

    std::thread writer([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (u32 iter = 1; iter <= kWriterIters; ++iter) {
            const u32 idx = iter & (kHotCount - 1u);
            const u64 addr = addr_for(idx);
            const u64 ver = static_cast<u64>(iter);
            const bool is_depth = (idx & 1u) != 0u;
            const vk::Format fmt =
                is_depth ? vk::Format::eD32SfloatS8Uint : vk::Format::eR16G16B16A16Sfloat;

            const TargetViewEntry e{
                .guest_addr = addr,
                .guest_size = 0x40000ull + (ver & 0xFFull) * 0x1000ull,
                .image = FakeImage((addr << 8) ^ (ver * 0x9E3779B97F4A7C15ull)),
                .image_view = FakeImageView((addr << 4) ^ (ver * 0xBF58476D1CE4E5B9ull)),
                .format = fmt,
                .width = 1280u + idx * 16u,
                .height = 720u + idx * 8u,
                .num_samples = ((ver & 1u) != 0u) ? 4u : 1u,
                .base_mip_level = static_cast<u32>(ver & 3u),
                .base_array_layer = static_cast<u32>((ver >> 2) & 7u),
                .layer_count = 1u + static_cast<u32>((ver >> 5) & 3u),
                .is_depth = is_depth,
                .has_stencil = is_depth && ((ver & 2u) != 0u),
                .generation = ver,
            };
            dir->Publish(e);

            if ((iter & 31u) == 0u) {
                dir->InvalidateAddress(addr_for((idx + 5u) & (kHotCount - 1u)));
            }
            if ((iter & 127u) == 0u) {
                const u64 r_begin = addr_for(8);
                dir->InvalidateRange(r_begin, r_begin + 4ull * 0x100000ull);
            }
        }
        done.store(true, std::memory_order_release);
    });

    std::array<std::thread, kNumReaders> readers;
    for (u32 r = 0; r < kNumReaders; ++r) {
        readers[r] = std::thread([&, r] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            u64 local_hits = 0;
            u32 probe = r * 7u;
            while (!done.load(std::memory_order_acquire) || local_hits < 64u) {
                const u32 idx = probe++ & (kHotCount - 1u);
                const u64 addr = addr_for(idx);
                const bool is_depth = (idx & 1u) != 0u;
                const vk::Format fmt =
                    is_depth ? vk::Format::eD32SfloatS8Uint : vk::Format::eR16G16B16A16Sfloat;
                const u32 w = 1280u + idx * 16u;
                const u32 h = 720u + idx * 8u;

                TargetViewEntry got{};
                if (dir->Lookup(addr, fmt, w, h, is_depth, got)) {
                    const u64 ver = got.generation;
                    assert(ver >= 1 && ver <= kWriterIters);
                    assert(got.guest_addr == addr);
                    assert(got.guest_size == 0x40000ull + (ver & 0xFFull) * 0x1000ull);
                    assert(got.image == FakeImage((addr << 8) ^ (ver * 0x9E3779B97F4A7C15ull)));
                    assert(got.image_view ==
                           FakeImageView((addr << 4) ^ (ver * 0xBF58476D1CE4E5B9ull)));
                    assert(got.format == fmt);
                    assert(got.width == w);
                    assert(got.height == h);
                    assert(got.num_samples == (((ver & 1u) != 0u) ? 4u : 1u));
                    assert(got.base_mip_level == static_cast<u32>(ver & 3u));
                    assert(got.base_array_layer == static_cast<u32>((ver >> 2) & 7u));
                    assert(got.layer_count == 1u + static_cast<u32>((ver >> 5) & 3u));
                    assert(got.is_depth == is_depth);
                    assert(got.has_stencil == (is_depth && ((ver & 2u) != 0u)));
                    assert(CanMergeSuspendResumeTarget(got) == (got.base_mip_level == 0u));
                    ++local_hits;
                }
                if (done.load(std::memory_order_acquire)) {
                    break;
                }
            }
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    }

    start.store(true, std::memory_order_release);
    writer.join();
    for (auto& t : readers) {
        t.join();
    }
}

// ---------------------------------------------------------------------------
// 2. WorkerInlineOpsState::RecordInlineEop + FlushPendingWbiWrites
// ---------------------------------------------------------------------------

struct MockMarker2Call {
    VkCommandBuffer cb{};
    VkPipelineStageFlags2 stage{};
    VkBuffer buf{};
    VkDeviceSize offset = 0;
    u32 marker = 0;
};

struct MockUpdateCall {
    VkCommandBuffer cb{};
    VkBuffer buf{};
    VkDeviceSize offset = 0;
    std::vector<u32> words{};
};

std::vector<MockMarker2Call>* g_marker2_log = nullptr;
std::vector<MockUpdateCall>* g_update_log = nullptr;
u32 g_barrier2_calls = 0;

VKAPI_ATTR void VKAPI_CALL MockCmdWriteBufferMarker2AMD(VkCommandBuffer commandBuffer,
                                                        VkPipelineStageFlags2 stage,
                                                        VkBuffer dstBuffer, VkDeviceSize dstOffset,
                                                        uint32_t marker) {
    if (g_marker2_log) {
        g_marker2_log->push_back(MockMarker2Call{
            .cb = commandBuffer,
            .stage = stage,
            .buf = dstBuffer,
            .offset = dstOffset,
            .marker = marker,
        });
    }
}

VKAPI_ATTR void VKAPI_CALL MockCmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                                               VkDeviceSize dstOffset, VkDeviceSize dataSize,
                                               const void* pData) {
    assert((dataSize % 4u) == 0u);
    MockUpdateCall call{};
    call.cb = commandBuffer;
    call.buf = dstBuffer;
    call.offset = dstOffset;
    call.words.resize(static_cast<std::size_t>(dataSize / 4u));
    std::memcpy(call.words.data(), pData, static_cast<std::size_t>(dataSize));
    if (g_update_log) {
        g_update_log->push_back(std::move(call));
    }
}

VKAPI_ATTR void VKAPI_CALL MockCmdPipelineBarrier2(VkCommandBuffer, const VkDependencyInfo*) {
    ++g_barrier2_calls;
}

void TestRecordInlineEopAndWbiBatch() {
    std::vector<MockMarker2Call> marker_calls;
    std::vector<MockUpdateCall> update_calls;
    g_marker2_log = &marker_calls;
    g_update_log = &update_calls;
    g_barrier2_calls = 0;

    vk::detail::DispatchLoaderDynamic dld{};
    dld.vkCmdWriteBufferMarker2AMD = &MockCmdWriteBufferMarker2AMD;
    dld.vkCmdUpdateBuffer = &MockCmdUpdateBuffer;
    dld.vkCmdPipelineBarrier2 = &MockCmdPipelineBarrier2;

    const vk::CommandBuffer cb = FakeCmdBuf(0xCAFE0001u);
    const vk::Buffer buf_a = FakeBuffer(0xBBBB0001ull);
    const vk::Buffer buf_b = FakeBuffer(0xBBBB0002ull);

    WorkerInlineOpsState state{};

    // 2a. AMD path (has_buffer_marker2 == true): 32-bit without interrupt, then 64-bit with interrupt
    assert(state.RecordInlineEop(cb, /*has_buffer_marker2=*/true, buf_a, 0x100, 0x50000100ull,
                                 0xCAFEBABE12345678ull, /*size_bytes=*/4, /*trigger_int=*/false,
                                 &dld));
    assert(marker_calls.size() == 1);
    assert(marker_calls[0].cb == static_cast<VkCommandBuffer>(cb));
    assert(marker_calls[0].stage == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
    assert(marker_calls[0].buf == static_cast<VkBuffer>(buf_a));
    assert(marker_calls[0].offset == 0x100);
    assert(marker_calls[0].marker == 0x12345678u);
    assert(state.pending_wbi_writes.empty());
    assert(state.cpu_visible_eops.empty());

    assert(state.RecordInlineEop(cb, /*has_buffer_marker2=*/true, buf_a, 0x200, 0x50000200ull,
                                 0xAABBCCDD11223344ull, /*size_bytes=*/8, /*trigger_int=*/true,
                                 &dld));
    assert(marker_calls.size() == 3);
    // High 32-bit word written FIRST at offset + 4, low 32-bit word SECOND at offset
    assert(marker_calls[1].offset == 0x204);
    assert(marker_calls[1].marker == 0xAABBCCDDu);
    assert(marker_calls[2].offset == 0x200);
    assert(marker_calls[2].marker == 0x11223344u);
    assert(state.pending_wbi_writes.empty());
    assert(state.cpu_visible_eops.size() == 1);
    assert(state.cpu_visible_eops[0].guest_addr == 0x50000200ull);
    assert(state.cpu_visible_eops[0].value == 0xAABBCCDD11223344ull);
    assert(state.cpu_visible_eops[0].data_sel == 2);
    assert(state.cpu_visible_eops[0].trigger_int);

    // 2b. Non-AMD fallback path (has_buffer_marker2 == false): contiguous + separate WBI batching
    state.Reset();
    marker_calls.clear();
    update_calls.clear();
    g_barrier2_calls = 0;

    // Three contiguous writes in buf_a (4B @ 0x400, 8B @ 0x404, 4B @ 0x40C) -> 1 coalesced 16B update!
    assert(state.RecordInlineEop(cb, false, buf_a, 0x400, 0x60000400ull, 0x9999999900000011ull, 4,
                                 true, &dld));
    assert(state.RecordInlineEop(cb, false, buf_a, 0x404, 0x60000404ull, 0x0000003300000022ull, 8,
                                 false, &dld));
    assert(state.RecordInlineEop(cb, false, buf_a, 0x40C, 0x6000040Cull, 0x00000044ull, 4, true,
                                 &dld));
    // Separate buffer write in buf_b (8B @ 0x80)
    assert(state.RecordInlineEop(cb, false, buf_b, 0x80, 0x70000080ull, 0xFEEDC0DECAFEBEEFull, 8,
                                 true, &dld));

    assert(marker_calls.empty());
    assert(state.pending_wbi_writes.size() == 4);
    assert(state.cpu_visible_eops.size() == 3);
    assert(state.cpu_visible_eops[0].data_sel == 1);
    assert(state.cpu_visible_eops[0].value == 0x00000011ull); // 32-bit masked
    assert(state.cpu_visible_eops[1].data_sel == 1);
    assert(state.cpu_visible_eops[1].value == 0x00000044ull);
    assert(state.cpu_visible_eops[2].data_sel == 2);
    assert(state.cpu_visible_eops[2].value == 0xFEEDC0DECAFEBEEFull);

    state.FlushPendingWbiWrites(cb, &dld);
    assert(state.pending_wbi_writes.empty());
    assert(update_calls.size() == 2);
    assert(g_barrier2_calls == 2); // pre-batch EOP barrier + post-batch visibility barrier

    assert(update_calls[0].buf == static_cast<VkBuffer>(buf_a));
    assert(update_calls[0].offset == 0x400);
    assert((update_calls[0].words == std::vector<u32>{0x11u, 0x22u, 0x33u, 0x44u}));

    assert(update_calls[1].buf == static_cast<VkBuffer>(buf_b));
    assert(update_calls[1].offset == 0x80);
    assert((update_calls[1].words == std::vector<u32>{0xCAFEBEEFu, 0xFEEDC0DEu}));

    // Same-address repeated WBI write must emit an intermediate WAW transfer barrier and preserve order
    update_calls.clear();
    g_barrier2_calls = 0;
    assert(state.RecordInlineEop(cb, false, buf_a, 0x500, 0x60000500ull, 1ull, 8, false, &dld));
    assert(state.RecordInlineEop(cb, false, buf_a, 0x500, 0x60000500ull, 2ull, 8, false, &dld));
    state.FlushPendingWbiWrites(cb, &dld);
    assert(update_calls.size() == 2);
    assert(g_barrier2_calls == 3); // pre + mid-WAW + post

    // Invalid inputs safely return false
    assert(!state.RecordInlineEop(cb, true, vk::Buffer{}, 0x100, 0x60000100ull, 1, 4, false, &dld));
    assert(!state.RecordInlineEop(cb, true, buf_a, 0x102, 0x60000102ull, 1, 4, false, &dld));
    assert(!state.RecordInlineEop(cb, true, buf_a, 0x100, 0ull, 1, 4, false, &dld));
    assert(!state.RecordInlineEop(cb, true, buf_a, 0x100, 0x60000100ull, 1, 0, false, &dld));
    assert(!state.RecordInlineEop(cb, true, buf_a, 0x100, 0x60000100ull, 1, 16, false, &dld));

    g_marker2_log = nullptr;
    g_update_log = nullptr;
}

// ---------------------------------------------------------------------------
// 3. WorkerInlineOpsState::ClassifyDma + 8-slot WAW/RAW tracker
// ---------------------------------------------------------------------------

void TestClassifyDmaAndWawTracker() {
    WorkerInlineOpsState state{};

    const std::array<std::pair<u64, u64>, 2> active_targets{{
        {0x100000000ull, 0x100800000ull}, // Color0 RT
        {0x110000000ull, 0x110400000ull}, // Depth DB
    }};
    const std::array<std::pair<u64, u64>, 2> pass_reads{{
        {0x200000000ull, 0x200010000ull}, // VB read by earlier draw
        {0x200100000ull, 0x200104000ull}, // CBV read by earlier draw
    }};

    // 3a. Independent copy and independent fill during an open pass -> HoistToPrologue
    const DmaOpDesc indep_copy = MakeCopyOp(0x300000000ull, 0x400000000ull, 0x1000u);
    assert(state.ClassifyDma(indep_copy, active_targets, pass_reads, /*pass_open=*/true) ==
           DmaPlacement::HoistToPrologue);
    assert(state.OverlapsTrackedCopies(0x300000800ull, 0x300000900ull));
    assert(!state.OverlapsTrackedCopies(0x300001000ull, 0x300002000ull));

    // Copying FROM pass_read_ranges (RAR) to a fresh destination is hazard-free -> HoistToPrologue
    const DmaOpDesc rar_copy = MakeCopyOp(0x300010000ull, 0x200000000ull, 0x1000u);
    assert(state.ClassifyDma(rar_copy, active_targets, pass_reads, true) ==
           DmaPlacement::HoistToPrologue);

    const DmaOpDesc indep_fill = MakeFillOp(0x300020000ull, 0x400u, 0xFFFFFFFFu);
    assert(state.ClassifyDma(indep_fill, active_targets, pass_reads, true) ==
           DmaPlacement::HoistToPrologue);

    // 3b. Copy/fill overlapping active RT/DB (dst WAW or src RAW) -> EmitInMainSuspend
    const DmaOpDesc write_into_rt = MakeCopyOp(0x100400000ull, 0x400010000ull, 0x1000u);
    assert(state.ClassifyDma(write_into_rt, active_targets, pass_reads, true) ==
           DmaPlacement::EmitInMainSuspend);

    const DmaOpDesc read_from_db = MakeCopyOp(0x300040000ull, 0x110200000ull, 0x1000u);
    assert(state.ClassifyDma(read_from_db, active_targets, pass_reads, true) ==
           DmaPlacement::EmitInMainSuspend);

    // 3c. Copy/fill writing into pass_read_ranges (WAR against earlier draw) -> EmitInMainSuspend
    const DmaOpDesc war_write = MakeCopyOp(0x20000F800ull, 0x400020000ull, 0x1000u);
    assert(state.ClassifyDma(war_write, active_targets, pass_reads, true) ==
           DmaPlacement::EmitInMainSuspend);

    // 3d. WAW and RAW between two DMAs via tracked_copies[8] -> EmitInMainSuspend!
    state.Reset();
    const DmaOpDesc dma1 = MakeCopyOp(0x500000000ull, 0x600000000ull, 0x2000u);
    assert(state.ClassifyDma(dma1, active_targets, pass_reads, true) ==
           DmaPlacement::HoistToPrologue);
    // Explicit NoteHoistedCopy right after ClassifyDma is idempotent on the same range
    assert(state.tracked_copy_cursor == 1u);
    state.NoteHoistedCopy(dma1.dst_addr, dma1.num_bytes);
    assert(state.tracked_copy_cursor == 1u);

    // WAW: dma2 overwrites [0x500001000, 0x500003000) overlapping dma1.dst
    const DmaOpDesc dma2_waw = MakeCopyOp(0x500001000ull, 0x600010000ull, 0x2000u);
    assert(state.ClassifyDma(dma2_waw, active_targets, pass_reads, true) ==
           DmaPlacement::EmitInMainSuspend);

    // RAW: dma3 reads from [0x500002800, 0x500003000) which dma2_waw wrote in main_cb!
    // Must NOT hoist ahead of dma2_waw -> EmitInMainSuspend!
    const DmaOpDesc dma3_raw = MakeCopyOp(0x500100000ull, 0x500002800ull, 0x800u);
    assert(state.ClassifyDma(dma3_raw, active_targets, pass_reads, true) ==
           DmaPlacement::EmitInMainSuspend);

    // Fill 8-slot circular tracker and check wrap-around behavior
    state.Reset();
    for (u32 i = 0; i < WorkerInlineOpsState::kMaxTrackedCopies; ++i) {
        const DmaOpDesc c = MakeCopyOp(0x700000000ull + static_cast<u64>(i) * 0x10000ull,
                                       0x800000000ull + static_cast<u64>(i) * 0x10000ull, 0x1000u);
        assert(state.ClassifyDma(c, active_targets, pass_reads, true) ==
               DmaPlacement::HoistToPrologue);
    }
    for (u32 i = 0; i < WorkerInlineOpsState::kMaxTrackedCopies; ++i) {
        const u64 base = 0x700000000ull + static_cast<u64>(i) * 0x10000ull;
        assert(state.OverlapsTrackedCopies(base, base + 0x1000u));
    }

    // 3e. pass_open == false -> EmitInMainSuspend (no open pass to hoist ahead of)
    state.Reset();
    assert(state.ClassifyDma(indep_copy, active_targets, pass_reads, /*pass_open=*/false) ==
           DmaPlacement::EmitInMainSuspend);

    // 3f. GDS, num_bytes == 0, null addresses, unaligned fill -> FallbackToCp
    assert(state.ClassifyDma(MakeCopyOp(0x1000, 0x2000, 64, /*dst_gds=*/true, false),
                             active_targets, pass_reads, true) == DmaPlacement::FallbackToCp);
    assert(state.ClassifyDma(MakeCopyOp(0x1000, 0x2000, 64, false, /*src_gds=*/true),
                             active_targets, pass_reads, true) == DmaPlacement::FallbackToCp);
    assert(state.ClassifyDma(MakeCopyOp(0x1000, 0x2000, 0), active_targets, pass_reads, true) ==
           DmaPlacement::FallbackToCp);
    assert(state.ClassifyDma(MakeCopyOp(0, 0x2000, 64), active_targets, pass_reads, true) ==
           DmaPlacement::FallbackToCp);
    assert(state.ClassifyDma(MakeCopyOp(0x1000, 0, 64), active_targets, pass_reads, true) ==
           DmaPlacement::FallbackToCp);
    assert(state.ClassifyDma(MakeFillOp(0x1002, 64, 0), active_targets, pass_reads, true) ==
           DmaPlacement::FallbackToCp);
}

// ---------------------------------------------------------------------------
// 4. Environment flags: BB_TARGET_VIEW_DIR, BB_WORKER_INLINE_EOP, BB_WORKER_DMA_HOIST
// ---------------------------------------------------------------------------

void TestEnvironmentFlags() {
    ScopedEnvVar g_dir{"BB_TARGET_VIEW_DIR", nullptr};
    ScopedEnvVar g_eop{"BB_WORKER_INLINE_EOP", nullptr};
    ScopedEnvVar g_dma{"BB_WORKER_DMA_HOIST", nullptr};

    // Defaults: all 1
    assert(TargetViewDirEnabled());
    assert(WorkerInlineEopEnabled());
    assert(WorkerDmaHoistEnabled());

    // BB_TARGET_VIEW_DIR=0 disables Lookup and Publish, =1 restores
    {
        auto dir = std::make_unique<TargetViewDirectory>();
        TargetViewEntry e{};
        e.guest_addr = 0x900000000ull;
        e.guest_size = 0x10000ull;
        e.image = FakeImage(1);
        e.image_view = FakeImageView(2);
        e.format = vk::Format::eR8G8B8A8Unorm;
        e.width = 512;
        e.height = 512;
        dir->Publish(e);

        TargetViewEntry out{};
        assert(dir->Lookup(0x900000000ull, vk::Format::eR8G8B8A8Unorm, 512, 512, false, out));

        ScopedEnvVar::set("BB_TARGET_VIEW_DIR", "0");
        assert(!TargetViewDirEnabled());
        assert(!dir->Lookup(0x900000000ull, vk::Format::eR8G8B8A8Unorm, 512, 512, false, out));

        ScopedEnvVar::set("BB_TARGET_VIEW_DIR", "1");
        assert(TargetViewDirEnabled());
        assert(dir->Lookup(0x900000000ull, vk::Format::eR8G8B8A8Unorm, 512, 512, false, out));
    }

    // BB_WORKER_INLINE_EOP=0 causes RecordInlineEop to return false cleanly
    {
        WorkerInlineOpsState state{};
        ScopedEnvVar::set("BB_WORKER_INLINE_EOP", "0");
        assert(!WorkerInlineEopEnabled());
        assert(!state.RecordInlineEop(FakeCmdBuf(1), false, FakeBuffer(1), 0x100, 0x100000ull, 42,
                                      4, true, nullptr));
        assert(state.pending_wbi_writes.empty());
        assert(state.cpu_visible_eops.empty());

        ScopedEnvVar::set("BB_WORKER_INLINE_EOP", "1");
        assert(WorkerInlineEopEnabled());
        assert(state.RecordInlineEop(FakeCmdBuf(1), false, FakeBuffer(1), 0x100, 0x100000ull, 42,
                                     4, true, nullptr));
        assert(state.pending_wbi_writes.size() == 1);
        assert(state.cpu_visible_eops.size() == 1);
    }

    // BB_WORKER_DMA_HOIST=0 suppresses HoistToPrologue in favor of EmitInMainSuspend
    {
        WorkerInlineOpsState state{};
        const DmaOpDesc op = MakeCopyOp(0xA00000000ull, 0xB00000000ull, 256);
        ScopedEnvVar::set("BB_WORKER_DMA_HOIST", "0");
        assert(!WorkerDmaHoistEnabled());
        assert(state.ClassifyDma(op, {}, {}, /*pass_open=*/true) ==
               DmaPlacement::EmitInMainSuspend);

        ScopedEnvVar::set("BB_WORKER_DMA_HOIST", "1");
        assert(WorkerDmaHoistEnabled());
        state.Reset();
        assert(state.ClassifyDma(op, {}, {}, /*pass_open=*/true) == DmaPlacement::HoistToPrologue);
    }
}

} // namespace

int main() {
    TestTargetViewDirectoryFunctional();
    TestTargetViewDirectoryMultithreadedStress();
    TestRecordInlineEopAndWbiBatch();
    TestClassifyDmaAndWawTracker();
    TestEnvironmentFlags();
    std::printf("wave5-inline-eop-dma-target-dir-test: ALL PASSED\n");
    return 0;
}

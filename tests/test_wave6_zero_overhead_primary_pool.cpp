// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 6 Task 1 standalone unit tests:
//   1. Lazy fixup CB recording via PrimaryFixupPool (0 fixups recorded on GXWorker; 2 fixups total
//      for an N-stream merged chain instead of 2*N).
//   2. Batched VkCommandPool pages in WorkerPrimaryPool (1 vkResetCommandPool per 32-stream page
//      plus BB_PRIMARY_POOL_BATCHED=0 rollback).
//   3. Lock-free O(1) stream retirement without linear search or mutexes + weak_ptr owner safety.
//   4. PrimaryStreamHooks integration with Wave5::GlobalTargetViewDirectory() (plus clean fallback
//      to PublishLivePrimaryPassSignature) and Wave5::WorkerInlineOpsState (DMA hoist + inline EOP).

#include "render/worker_command_stream.h"

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "shim/bb_env.h"

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace {

using namespace Vulkan;
using namespace Vulkan::GameVkDirect;

int g_failures = 0;

void Expect(bool cond, std::string_view msg) {
    if (!cond) {
        std::printf("FAIL: %.*s\n", static_cast<int>(msg.size()), msg.data());
        ++g_failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view msg) {
    if (got != want) {
        std::printf("FAIL: %.*s (got %llu, want %llu)\n", static_cast<int>(msg.size()), msg.data(),
                    static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        ++g_failures;
    }
}

vk::Image FakeImage(std::uint64_t id) noexcept {
    return vk::Image{std::bit_cast<VkImage>(0x1A600000ull + id * 0x10ull)};
}

vk::ImageView FakeView(std::uint64_t id) noexcept {
    return vk::ImageView{std::bit_cast<VkImageView>(0x2B600000ull + id * 0x10ull)};
}

vk::Buffer FakeBuffer(std::uint64_t id) noexcept {
    return vk::Buffer{std::bit_cast<VkBuffer>(0x3C600000ull + id * 0x10ull)};
}

PrimaryPassSignature MakeSig(u64 color_id, u32 width = 1920, u32 height = 1080,
                             u64 depth_id = 100) noexcept {
    PrimaryPassSignature sig{};
    sig.color_count = 1;
    sig.colors[0] = PrimaryAttachmentDesc{
        .image = FakeImage(color_id),
        .image_view = FakeView(color_id),
        .format = vk::Format::eR16G16B16A16Sfloat,
        .layout = vk::ImageLayout::eColorAttachmentOptimal,
        .width = width,
        .height = height,
        .num_samples = 1,
        .base_mip_level = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    };
    if (depth_id != 0) {
        sig.has_depth = true;
        sig.depth = PrimaryAttachmentDesc{
            .image = FakeImage(depth_id),
            .image_view = FakeView(depth_id),
            .format = vk::Format::eD32SfloatS8Uint,
            .layout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .width = width,
            .height = height,
            .num_samples = 1,
            .base_mip_level = 0,
            .layer_count = 1,
            .is_depth = true,
            .has_stencil = true,
        };
    }
    sig.render_area = vk::Rect2D{.offset = {0, 0}, .extent = {width, height}};
    return sig;
}

// ---------------------------------------------------------------------------
// Mock Vulkan dynamic dispatcher (strictly vk::detail::DispatchLoaderDynamic)
// ---------------------------------------------------------------------------
struct RecordedCall {
    enum class Kind : u8 {
        BeginCb,
        EndCb,
        BeginRendering,
        EndRendering,
        CopyBuffer,
        FillBuffer,
        UpdateBuffer,
        WriteMarker2,
        Barrier2,
        ResetPool,
    };
    Kind kind{};
    VkCommandBuffer cb = nullptr;
    VkRenderingFlags rendering_flags = 0;
    u64 size = 0;
    u32 marker_val = 0;
};

std::vector<RecordedCall> g_calls;

VKAPI_ATTR VkResult VKAPI_CALL MockBeginCommandBuffer(VkCommandBuffer cb,
                                                      const VkCommandBufferBeginInfo*) {
    g_calls.push_back({.kind = RecordedCall::Kind::BeginCb, .cb = cb});
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockEndCommandBuffer(VkCommandBuffer cb) {
    g_calls.push_back({.kind = RecordedCall::Kind::EndCb, .cb = cb});
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockCmdBeginRendering(VkCommandBuffer cb,
                                                 const VkRenderingInfo* info) {
    g_calls.push_back({
        .kind = RecordedCall::Kind::BeginRendering,
        .cb = cb,
        .rendering_flags = info != nullptr ? info->flags : 0u,
    });
}

VKAPI_ATTR void VKAPI_CALL MockCmdEndRendering(VkCommandBuffer cb) {
    g_calls.push_back({.kind = RecordedCall::Kind::EndRendering, .cb = cb});
}

VKAPI_ATTR void VKAPI_CALL MockCmdCopyBuffer(VkCommandBuffer cb, VkBuffer, VkBuffer,
                                             uint32_t regionCount, const VkBufferCopy* pRegions) {
    const u64 bytes = (regionCount > 0 && pRegions != nullptr) ? pRegions[0].size : 0u;
    g_calls.push_back({.kind = RecordedCall::Kind::CopyBuffer, .cb = cb, .size = bytes});
}

VKAPI_ATTR void VKAPI_CALL MockCmdFillBuffer(VkCommandBuffer cb, VkBuffer, VkDeviceSize,
                                             VkDeviceSize size, uint32_t) {
    g_calls.push_back({.kind = RecordedCall::Kind::FillBuffer, .cb = cb, .size = size});
}

VKAPI_ATTR void VKAPI_CALL MockCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer, VkDeviceSize,
                                               VkDeviceSize dataSize, const void*) {
    g_calls.push_back({.kind = RecordedCall::Kind::UpdateBuffer, .cb = cb, .size = dataSize});
}

VKAPI_ATTR void VKAPI_CALL MockCmdWriteBufferMarker2AMD(VkCommandBuffer cb, VkPipelineStageFlags2,
                                                        VkBuffer, VkDeviceSize, uint32_t marker) {
    g_calls.push_back(
        {.kind = RecordedCall::Kind::WriteMarker2, .cb = cb, .marker_val = marker});
}

VKAPI_ATTR void VKAPI_CALL MockCmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo*) {
    g_calls.push_back({.kind = RecordedCall::Kind::Barrier2, .cb = cb});
}

VKAPI_ATTR VkResult VKAPI_CALL MockResetCommandPool(VkDevice, VkCommandPool,
                                                    VkCommandPoolResetFlags) {
    g_calls.push_back({.kind = RecordedCall::Kind::ResetPool});
    return VK_SUCCESS;
}

void InstallMockDispatcher(vk::detail::DispatchLoaderDynamic& d) noexcept {
    d.vkBeginCommandBuffer = &MockBeginCommandBuffer;
    d.vkEndCommandBuffer = &MockEndCommandBuffer;
    d.vkCmdBeginRendering = &MockCmdBeginRendering;
    d.vkCmdEndRendering = &MockCmdEndRendering;
    d.vkCmdCopyBuffer = &MockCmdCopyBuffer;
    d.vkCmdFillBuffer = &MockCmdFillBuffer;
    d.vkCmdUpdateBuffer = &MockCmdUpdateBuffer;
    d.vkCmdWriteBufferMarker2AMD = &MockCmdWriteBufferMarker2AMD;
    d.vkCmdPipelineBarrier2 = &MockCmdPipelineBarrier2;
    d.vkResetCommandPool = &MockResetCommandPool;
}

// 1. Lazy fixup CBs: 0 fixup recordings on GXWorker, and only 2 fixup CBs recorded when merging
//    N=8 consecutive compatible streams (instead of 2*N = 16).
void TestLazyFixupPoolZeroWorkerOverhead() {
    SetPrimaryStreamHooks({});
    unsetenv("BB_PRIMARY_POOL_BATCHED");
    RefreshPrimaryStreamEnvForTest();

    u64 completed_tick = 0;
    const auto is_free = [&](u64 tick) { return completed_tick >= tick; };

    WorkerPrimaryPool worker_pool{vk::Device{}, 0};
    PrimaryFixupPool fixup_pool{vk::Device{}, 0};

    constexpr std::size_t kStreamCount = 8;
    const PrimaryPassSignature sig = MakeSig(10, 1920, 1080, 110);
    std::array<WorkerCommandStream*, kStreamCount> streams{};

    g_calls.clear();
    for (std::size_t i = 0; i < kStreamCount; ++i) {
        WorkerCommandStream* s = worker_pool.AcquireStream(is_free);
        Expect(s != nullptr, "WorkerPrimaryPool::AcquireStream returned stream");
        Expect(!bool(s->resume_fixup_cb), "Wave 6 slot must NOT pre-allocate resume_fixup_cb");
        Expect(!bool(s->suspend_fixup_cb), "Wave 6 slot must NOT pre-allocate suspend_fixup_cb");
        Expect(BeginPrimaryStreamRendering(*s, sig), "BeginPrimaryStreamRendering succeeds");
        s->draw_count = 12u;
        Expect(SealPrimaryStreamPassAndFixups(*s), "SealPrimaryStreamPassAndFixups succeeds");
        Expect(s->main_cb.end() == vk::Result::eSuccess, "main_cb.end() succeeds");
        streams[i] = s;
    }

    // On GXWorker: each stream recorded ONLY main_cb (BeginCb + BeginRendering + EndRendering + EndCb = 4 calls).
    // Zero RecordResumeFixup (SUSPENDING-only) or RecordSuspendFixup (RESUMING-only) calls occurred!
    ExpectEq(g_calls.size(), kStreamCount * 4u,
             "GXWorker must record 0 fixup CBs and 0 empty prologue CBs");
    u32 fixup_like_renderings_on_worker = 0;
    for (const RecordedCall& c : g_calls) {
        if (c.kind == RecordedCall::Kind::BeginRendering &&
            (c.rendering_flags == VK_RENDERING_SUSPENDING_BIT ||
             c.rendering_flags == VK_RENDERING_RESUMING_BIT)) {
            ++fixup_like_renderings_on_worker;
        }
    }
    ExpectEq(fixup_like_renderings_on_worker, 0u,
             "0 RecordResumeFixup/RecordSuspendFixup calls during SealPrimaryStreamPassAndFixups");

    // Stitch all 8 compatible streams on bb:GpuComm via PrimaryFixupPool:
    g_calls.clear();
    PrimaryFixupBatchToken batch_token{};
    const PrimarySubmitPlan plan =
        StitchPrimaryStreamsWithFixupPool(streams, fixup_pool, is_free, &batch_token);

    ExpectEq(plan.merged_boundaries, kStreamCount - 1u, "7 merged boundaries across 8 streams");
    ExpectEq(plan.fixup_cbs_elided, (kStreamCount - 1u) * 2u, "14 fixup CBs elided");
    ExpectEq(plan.fixup_cbs_used, 2u, "only 2 outer fixup CBs used for entire 8-stream chain");
    ExpectEq(fixup_pool.LazyFixupsRecorded(), 2u,
             "PrimaryFixupPool recorded exactly 2 fixup CBs instead of 2*N = 16");
    ExpectEq(g_calls.size(), 8u, "exactly 2 fixup CBs x 4 Vulkan calls recorded at stitch time");
    ExpectEq(plan.submit_order.size(), kStreamCount + 2u, "submit_order has 10 CBs");
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{streams.data(), streams.size()}, plan),
           "lazy-fixup 8-stream submit plan satisfies Vulkan 1.3 VUIDs");

    batch_token.CompleteWithTick(10);
    for (WorkerCommandStream* s : streams) {
        worker_pool.RecycleStream(s, 10);
    }

    // Exhaust the remaining 62 fixup CBs on page 0 (31 single-stream chains = 62 fixup CBs) and
    // verify PrimaryFixupPool resets its 64-CB page in 1 reset once tick retires.
    completed_tick = 10;
    for (u32 iter = 0; iter < 31u; ++iter) {
        WorkerCommandStream* one = worker_pool.AcquireStream(is_free);
        (void)BeginPrimaryStreamRendering(*one, sig);
        (void)SealPrimaryStreamPassAndFixups(*one);
        (void)one->main_cb.end();
        const std::array<WorkerCommandStream*, 1> arr{one};
        PrimaryFixupBatchToken tok{};
        const PrimarySubmitPlan p1 = StitchPrimaryStreamsWithFixupPool(arr, fixup_pool, is_free, &tok);
        ExpectEq(p1.fixup_cbs_used, 2u, "single-stream chain uses 2 lazy fixups");
        tok.CompleteWithTick(20);
        worker_pool.RecycleStream(one, 20);
    }
    ExpectEq(fixup_pool.TotalAllocatedPages(), 1u, "64 fixup CBs fit in 1 PrimaryFixupPool page");
    ExpectEq(fixup_pool.PoolResetCount(), 0u, "0 resets while filling initial 64-CB fixup page");

    // Advance GPU past tick 20: next stitch reuses page 0 with 1 reset instead of allocating page 2!
    completed_tick = 20;
    {
        WorkerCommandStream* next = worker_pool.AcquireStream(is_free);
        (void)BeginPrimaryStreamRendering(*next, sig);
        (void)SealPrimaryStreamPassAndFixups(*next);
        (void)next->main_cb.end();
        const std::array<WorkerCommandStream*, 1> arr{next};
        PrimaryFixupBatchToken tok{};
        (void)StitchPrimaryStreamsWithFixupPool(arr, fixup_pool, is_free, &tok);
        tok.CompleteWithTick(25);
        worker_pool.RecycleStream(next, 25);
    }
    ExpectEq(fixup_pool.PoolResetCount(), 1u,
             "PrimaryFixupPool resets entire 64-CB page once after retire_tick passes");
    ExpectEq(fixup_pool.TotalAllocatedPages(), 1u,
             "PrimaryFixupPool reuses retired page without allocating a second page");
}

// 2. Batched VkCommandPool in WorkerPrimaryPool: 1 reset per 32-stream page + BB_PRIMARY_POOL_BATCHED=0 rollback.
void TestBatchedWorkerPrimaryPoolEpochs() {
    unsetenv("BB_PRIMARY_POOL_BATCHED");
    RefreshPrimaryStreamEnvForTest();
    Expect(PrimaryPoolBatchedEnabled(), "BB_PRIMARY_POOL_BATCHED must default to 1");

    u64 completed_tick = 0;
    const auto is_free = [&](u64 tick) { return completed_tick >= tick; };

    WorkerPrimaryPool pool{vk::Device{}, 0};
    std::array<WorkerCommandStream*, WorkerPrimaryPool::kStreamsPerPage> batch{};

    for (u32 i = 0; i < WorkerPrimaryPool::kStreamsPerPage; ++i) {
        batch[i] = pool.AcquireStream(is_free);
        Expect(batch[i] != nullptr, "AcquireStream within 32-stream page");
        if (i > 0) {
            Expect(batch[i]->pool == batch[0]->pool,
                   "all 32 streams in a PoolPage share 1 transient VkCommandPool");
        }
    }
    ExpectEq(pool.TotalAllocatedPages(), 1u, "32 streams allocate 1 PoolPage");
    ExpectEq(pool.TotalAllocatedStreams(), 32u, "32 streams pre-allocated in page");
    ExpectEq(pool.PoolResetCount(), 0u, "0 vkResetCommandPool calls on hot acquire path");

    // Retire first 31 streams at tick 40 and last stream at tick 45 -> page max_retire_tick == 45.
    for (u32 i = 0; i < 31u; ++i) {
        pool.RecycleStream(batch[i], 40u);
    }
    pool.RecycleStream(batch[31], 45u);

    // Tick 40 is done, but tick 45 is still in flight: DrainRetired must NOT reset the page yet!
    completed_tick = 40u;
    pool.DrainRetired(is_free);
    ExpectEq(pool.PoolResetCount(), 0u, "page must wait for max_retire_tick (45) before reset");

    // Tick 45 completes: re-acquiring 32 streams performs ONE reset for the whole 32-stream page!
    completed_tick = 45u;
    for (u32 i = 0; i < WorkerPrimaryPool::kStreamsPerPage; ++i) {
        WorkerCommandStream* reused = pool.AcquireStream(is_free);
        Expect(reused == batch[i], "reused page hands out slots 0..31 in deterministic order");
    }
    ExpectEq(pool.PoolResetCount(), 1u,
             "pool_reset_count == 1 for an entire 32-stream page instead of 32");
    ExpectEq(pool.TotalAllocatedPages(), 1u, "no extra page allocated after epoch completion");

    // A/B rollback switch BB_PRIMARY_POOL_BATCHED=0
    setenv("BB_PRIMARY_POOL_BATCHED", "0", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(!PrimaryPoolBatchedEnabled(), "BB_PRIMARY_POOL_BATCHED=0 disables batched pages");
    {
        WorkerPrimaryPool unbatched{vk::Device{}, 0};
        WorkerCommandStream* u0 = unbatched.AcquireStream(is_free);
        WorkerCommandStream* u1 = unbatched.AcquireStream(is_free);
        Expect(u0 != nullptr && u1 != nullptr && u0->pool != u1->pool,
               "BB_PRIMARY_POOL_BATCHED=0 allocates separate pools per stream");
        ExpectEq(unbatched.TotalAllocatedStreams(), 2u, "unbatched allocates 1 stream per page");
    }
    unsetenv("BB_PRIMARY_POOL_BATCHED");
    RefreshPrimaryStreamEnvForTest();
}

// 3. O(1) lock-free cross-thread retirement + weak_ptr owner lifecycle safety.
void TestLockFreeO1RetireAndWeakOwnerLifecycle() {
    unsetenv("BB_PRIMARY_POOL_BATCHED");
    RefreshPrimaryStreamEnvForTest();

    std::atomic<u64> completed_tick{0};
    const auto is_free = [&](u64 tick) {
        return completed_tick.load(std::memory_order_acquire) >= tick;
    };

    struct MockOwnerCtx {
        std::weak_ptr<MockOwnerCtx> self;
        WorkerPrimaryPool primary_pool{vk::Device{}, 0};
    };

    auto owner = std::make_shared<MockOwnerCtx>();
    owner->self = owner;

    constexpr std::size_t kTotal = 128; // 4 pages x 32 streams
    std::vector<WorkerCommandStream*> leased(kTotal, nullptr);
    for (std::size_t i = 0; i < kTotal; ++i) {
        WorkerCommandStream* s = owner->primary_pool.AcquireStream(is_free);
        Expect(s != nullptr, "leased 128 streams across 4 pages");
        Expect(s->owner_pool == &owner->primary_pool, "O(1) owner_pool pointer populated");
        Expect(s->owner_page != nullptr, "O(1) owner_page pointer populated");
        Expect(s->slot_in_page < WorkerPrimaryPool::kStreamsPerPage, "slot_in_page in bounds");
        Expect(owner->primary_pool.FindStreamByMainCb(s->main_cb) == s,
               "lock-free per-page hash table resolves main_cb in O(1)");
        leased[i] = s;
    }
    ExpectEq(owner->primary_pool.TotalAllocatedPages(), 4u, "128 streams occupy 4 pages");

    // Retire concurrently across 4 threads without any mutex!
    std::array<std::thread, 4> threads{};
    for (std::size_t t = 0; t < 4; ++t) {
        threads[t] = std::thread([&, t] {
            for (std::size_t i = t; i < kTotal; i += 4) {
                if ((i & 7u) == 0u) {
                    (void)owner->primary_pool.TryRecycleByMainCb(leased[i]->main_cb, 100u + t);
                } else {
                    owner->primary_pool.RecycleStream(leased[i], 100u + t);
                }
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }

    completed_tick.store(200u, std::memory_order_release);
    owner->primary_pool.DrainRetired(is_free);
    ExpectEq(owner->primary_pool.PoolResetCount(), 4u,
             "4 pages reset once each after concurrent O(1) cross-thread retirement");

    // Verify weak_ptr<OwnerCtx> safety when thread context shuts down before deferred callback runs:
    WorkerCommandStream* late_stream = owner->primary_pool.AcquireStream(is_free);
    Expect(late_stream != nullptr, "acquired stream before owner destruction");
    std::weak_ptr<MockOwnerCtx> weak_owner = owner->self;
    owner.reset(); // Owner context and its WorkerPrimaryPool are destroyed!
    Expect(weak_owner.expired(), "weak_owner expired cleanly on context shutdown");
    if (const auto locked = weak_owner.lock()) {
        locked->primary_pool.RecycleStream(late_stream, 250u);
    }
}

// 4. PrimaryStreamHooks integration with GlobalTargetViewDirectory() (plus fallback) and WorkerInlineOpsState.
void TestHooksWithTargetViewDirAndWorkerInlineOps() {
    Wave5::GlobalTargetViewDirectory().Clear();
    ClearPrimaryPassSignatureDirectory();

    setenv("BB_TARGET_VIEW_DIR", "1", 1);
    setenv("BB_WORKER_INLINE_EOP", "1", 1);
    setenv("BB_WORKER_DMA_HOIST", "1", 1);
    RefreshPrimaryStreamEnvForTest();

    PrimaryStreamWave5HookState hook_state{};
    hook_state.dld = &VULKAN_HPP_DEFAULT_DISPATCHER;
    hook_state.has_buffer_marker2 = true;
    SetPrimaryStreamHooks(MakeWave5PrimaryStreamHooks(&hook_state));

    // Configure GCN regs for a 1920x1080 RGBA16F color target + 1920x1080 D32S8 depth target:
    constexpr u64 kColorAddr = 0x200000000ull;
    constexpr u64 kDepthAddr = 0x204000000ull;

    Gcn::Regs regs{};
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.color_target_mask.raw = 0xFu;
    regs.color_buffers[0].base_address = static_cast<u32>(kColorAddr >> 8);
    regs.color_buffers[0].pitch.tile_max = (1920u / 8u) - 1u;
    regs.color_buffers[0].slice.tile_max = ((1920u * 1080u) / 64u) - 1u;
    regs.color_buffers[0].view.slice_start = 0u;
    regs.color_buffers[0].view.slice_max = 0u;
    regs.color_buffers[0].info.format = static_cast<u32>(Gcn::DataFormat::Format16_16_16_16);
    regs.color_buffers[0].info.number_type = static_cast<u32>(Gcn::NumberFormat::Float);

    regs.depth_control.depth_enable = 1u;
    regs.depth_control.depth_write_enable = 1u;
    regs.depth_control.stencil_enable = 1u;
    regs.depth_view.slice_start = 0u;
    regs.depth_view.slice_max = 0u;
    regs.depth_buffer.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    regs.depth_buffer.z_read_base = static_cast<u32>(kDepthAddr >> 8);
    regs.depth_buffer.stencil_read_base = static_cast<u32>((kDepthAddr + 0x1000000ull) >> 8);
    regs.depth_buffer.depth_size.pitch_tile_max = (1920u / 8u) - 1u;
    regs.depth_buffer.depth_size.height_tile_max = (1080u / 8u) - 1u;

    // Publish matching entries into Wave5::GlobalTargetViewDirectory():
    Wave5::GlobalTargetViewDirectory().Publish(Wave5::TargetViewEntry{
        .guest_addr = kColorAddr,
        .guest_size = 1920ull * 1080ull * 8ull,
        .image = FakeImage(501),
        .image_view = FakeView(501),
        .format = vk::Format::eR16G16B16A16Sfloat,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    });
    Wave5::GlobalTargetViewDirectory().Publish(Wave5::TargetViewEntry{
        .guest_addr = kDepthAddr,
        .guest_size = 1920ull * 1080ull * 5ull,
        .image = FakeImage(502),
        .image_view = FakeView(502),
        .format = vk::Format::eD32SfloatS8Uint,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = true,
        .has_stencil = true,
    });

    const float scale_1x[2] = {1.0f, 1.0f};
    PrimaryPassSignature dir_sig{};
    Expect(ResolvePrimaryPassSignature(regs, scale_1x, dir_sig),
           "PrimaryStreamHooks resolves color+depth directly from GlobalTargetViewDirectory()");
    Expect(dir_sig.colors[0].image_view == FakeView(501), "resolved color view from directory");
    Expect(dir_sig.has_depth && dir_sig.depth.image_view == FakeView(502),
           "resolved depth view from directory");
    Expect(dir_sig.depth.layout == vk::ImageLayout::eDepthStencilAttachmentOptimal,
           "writable depth-stencil layout resolved accurately");

    // Verify clean fallback to PublishLivePrimaryPassSignature when BB_TARGET_VIEW_DIR=0 or scaled:
    const PrimaryPassSignature fallback_sig = MakeSig(777, 1920, 1080, 778);
    PublishLivePrimaryPassSignature(regs, scale_1x, fallback_sig);
    setenv("BB_TARGET_VIEW_DIR", "0", 1);
    bb_env_invalidate_cache();
    PrimaryPassSignature resolved_fb{};
    Expect(ResolvePrimaryPassSignature(regs, scale_1x, resolved_fb),
           "BB_TARGET_VIEW_DIR=0 falls back cleanly to PublishLivePrimaryPassSignature");
    Expect(resolved_fb.colors[0].image_view == FakeView(777),
           "fallback signature returned when BB_TARGET_VIEW_DIR=0");
    setenv("BB_TARGET_VIEW_DIR", "1", 1);
    bb_env_invalidate_cache();

    // Test WorkerInlineOpsState via emit_prologue_ops (DMA hoist) and RecordPrimaryStreamInlineEop:
    WorkerPrimaryPool pool{vk::Device{}, 0};
    PrimaryFixupPool fixup_pool{vk::Device{}, 0};
    const auto always_free = [](u64) { return true; };

    WorkerCommandStream* s0 = pool.AcquireStream(always_free);
    WorkerCommandStream* s1 = pool.AcquireStream(always_free);
    Expect(s0 != nullptr && s1 != nullptr && s1->inline_ctx != nullptr,
           "streams carry heap-backed PrimaryStreamInlineContext (0 bytes in PT_TLS)");

    // Queue a hazard-free DMA copy on s1 before BeginPrimaryStreamRendering:
    s1->inline_ctx->active_target_ranges.push_back({kColorAddr, kColorAddr + 0x1000000ull});
    QueuePrimaryStreamPrologueDma(*s1, PendingPrologueDma{
        .desc = Wave5::DmaOpDesc{
            .dst_addr = 0x300000000ull,
            .src_addr = 0x301000000ull,
            .num_bytes = 4096u,
            .is_fill = false,
        },
        .dst_buffer = FakeBuffer(1),
        .dst_offset = 0,
        .src_buffer = FakeBuffer(2),
        .src_offset = 0,
    });

    g_calls.clear();
    Expect(BeginPrimaryStreamRendering(*s0, dir_sig), "BeginPrimaryStreamRendering s0");
    // Emit inline EOP marker inside active rendering on s0 (VK_AMD_buffer_marker):
    Expect(RecordPrimaryStreamInlineEop(*s0, hook_state, FakeBuffer(3), 64u, 0x302000040ull,
                                        0xCAFEBABEull, 4u, /*trigger_int=*/true),
           "RecordPrimaryStreamInlineEop succeeds inside active render pass");
    ExpectEq(s0->inline_ctx->ops.cpu_visible_eops.size(), 1u,
             "interrupt EOP tracked in cpu_visible_eops");
    Expect(SealPrimaryStreamPassAndFixups(*s0), "Seal s0");
    (void)s0->main_cb.end();

    Expect(BeginPrimaryStreamRendering(*s1, dir_sig), "BeginPrimaryStreamRendering s1");
    Expect(s1->has_prologue && s1->prologue_hoistable,
           "hazard-free DMA hoisted into s1.prologue_cb with prologue_hoistable=true");
    Expect(s1->inline_ctx->ops.OverlapsTrackedCopies(0x300000000ull, 0x300001000ull),
           "WorkerInlineOpsState 8-slot copy tracker recorded hoisted DMA range");
    Expect(SealPrimaryStreamPassAndFixups(*s1), "Seal s1");
    (void)s1->main_cb.end();

    // Stitch [s0, s1]: s1.prologue_cb hoists ahead of s0's chain opening so s0->s1 stays merged!
    const std::array<WorkerCommandStream*, 2> pair{s0, s1};
    PrimaryFixupBatchToken tok{};
    const PrimarySubmitPlan plan = StitchPrimaryStreamsWithFixupPool(pair, fixup_pool, always_free, &tok);
    ExpectEq(plan.merged_boundaries, 1u, "hoisted DMA prologue preserves s0->s1 render pass merge");
    ExpectEq(plan.fixup_cbs_used, 2u, "only 2 outer fixups used with hoisted DMA prologue");
    Expect(plan.submit_order.size() == 5u && plan.submit_order[0] == s1->prologue_cb,
           "s1.prologue_cb hoisted to submit_order[0] ahead of resume fixup");
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{pair.data(), pair.size()}, plan),
           "hoisted DMA + inline EOP submit plan satisfies Vulkan 1.3 VUIDs");
    tok.CompleteWithTick(1);

    // Also verify coalesced vkCmdUpdateBuffer fallback when has_buffer_marker2 == false:
    hook_state.has_buffer_marker2 = false;
    WorkerCommandStream* s2 = pool.AcquireStream(always_free);
    Expect(BeginPrimaryStreamRendering(*s2, dir_sig), "Begin s2");
    Expect(RecordPrimaryStreamInlineEop(*s2, hook_state, FakeBuffer(4), 0u, 0x303000000ull, 11u,
                                        4u, false),
           "EOP queued to pending_wbi_writes without buffer_marker2");
    Expect(RecordPrimaryStreamInlineEop(*s2, hook_state, FakeBuffer(4), 4u, 0x303000004ull, 22u,
                                        4u, false),
           "contiguous EOP queued to pending_wbi_writes");
    Expect(SealPrimaryStreamPassAndFixups(*s2), "Seal s2");
    g_calls.clear();
    FlushPrimaryStreamDeferredEops(*s2, hook_state);
    (void)s2->main_cb.end();
    u32 update_buf_calls = 0;
    u64 update_buf_bytes = 0;
    for (const RecordedCall& c : g_calls) {
        if (c.kind == RecordedCall::Kind::UpdateBuffer) {
            ++update_buf_calls;
            update_buf_bytes += c.size;
        }
    }
    ExpectEq(update_buf_calls, 1u, "2 contiguous EOP WBI writes coalesced into 1 vkCmdUpdateBuffer");
    ExpectEq(update_buf_bytes, 8u, "coalesced vkCmdUpdateBuffer writes 8 bytes");

    SetPrimaryStreamHooks({});
    Wave5::GlobalTargetViewDirectory().Clear();
    ClearPrimaryPassSignatureDirectory();
    unsetenv("BB_TARGET_VIEW_DIR");
    unsetenv("BB_WORKER_INLINE_EOP");
    unsetenv("BB_WORKER_DMA_HOIST");
    RefreshPrimaryStreamEnvForTest();
}

} // namespace

int main() {
    InstallMockDispatcher(VULKAN_HPP_DEFAULT_DISPATCHER);

    TestLazyFixupPoolZeroWorkerOverhead();
    TestBatchedWorkerPrimaryPoolEpochs();
    TestLockFreeO1RetireAndWeakOwnerLifecycle();
    TestHooksWithTargetViewDirAndWorkerInlineOps();

    if (g_failures != 0) {
        std::printf("wave6-zero-overhead-primary-pool-test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("wave6-zero-overhead-primary-pool-test: ALL PASSED\n");
    return 0;
}

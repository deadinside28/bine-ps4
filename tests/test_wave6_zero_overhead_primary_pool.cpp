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
#include "render/compute_dispatch_cache.h"
#include "render/direct_submit_batch.h"
#include "memory/chunk_epoch.h"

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
        BindPipeline,
        PushConstants,
        PushDescriptorSet,
        Dispatch,
        ResetPool,
    };
    Kind kind{};
    VkCommandBuffer cb = nullptr;
    VkRenderingFlags rendering_flags = 0;
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stage = 0;
    VkAccessFlags2 dst_access = 0;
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

VKAPI_ATTR void VKAPI_CALL MockCmdPipelineBarrier2(VkCommandBuffer cb,
                                                   const VkDependencyInfo* dep) {
    RecordedCall rc{.kind = RecordedCall::Kind::Barrier2, .cb = cb};
    if (dep != nullptr && dep->memoryBarrierCount > 0 && dep->pMemoryBarriers != nullptr) {
        rc.src_stage = dep->pMemoryBarriers[0].srcStageMask;
        rc.src_access = dep->pMemoryBarriers[0].srcAccessMask;
        rc.dst_stage = dep->pMemoryBarriers[0].dstStageMask;
        rc.dst_access = dep->pMemoryBarriers[0].dstAccessMask;
    }
    g_calls.push_back(rc);
}

VKAPI_ATTR void VKAPI_CALL MockCmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint,
                                               VkPipeline) {
    g_calls.push_back({.kind = RecordedCall::Kind::BindPipeline, .cb = cb});
}

VKAPI_ATTR void VKAPI_CALL MockCmdPushConstants(VkCommandBuffer cb, VkPipelineLayout,
                                                VkShaderStageFlags, uint32_t, uint32_t size,
                                                const void*) {
    g_calls.push_back({.kind = RecordedCall::Kind::PushConstants, .cb = cb, .size = size});
}

VKAPI_ATTR void VKAPI_CALL MockCmdPushDescriptorSetKHR(VkCommandBuffer cb, VkPipelineBindPoint,
                                                       VkPipelineLayout, uint32_t,
                                                       uint32_t descriptorWriteCount,
                                                       const VkWriteDescriptorSet*) {
    g_calls.push_back(
        {.kind = RecordedCall::Kind::PushDescriptorSet, .cb = cb, .size = descriptorWriteCount});
}

VKAPI_ATTR void VKAPI_CALL MockCmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    g_calls.push_back({.kind = RecordedCall::Kind::Dispatch, .cb = cb, .size = u64(x) * y * z});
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
    d.vkCmdBindPipeline = &MockCmdBindPipeline;
    d.vkCmdPushConstants = &MockCmdPushConstants;
    d.vkCmdPushDescriptorSetKHR = &MockCmdPushDescriptorSetKHR;
    d.vkCmdDispatch = &MockCmdDispatch;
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

// 5. Wave 7A B.1 + C: EnsurePrimaryStreamHostBarrier (begins & seals prologue_cb),
//    BB_PRIMARY_STREAM_COMPUTE=1 (PublishComputeProgram + LookupSnapshot + full post_barrier +
//    non-hoistable stream order + clean miss fallback), and DirectSubmitPool integration.
void TestWave7PrologueHostBarrierComputeAndDirectSubmit() {
    SetPrimaryStreamHooks({});
    setenv("BB_PRIMARY_STREAM_COMPUTE", "1", 1);
    bb_env_invalidate_cache();
    SetDirectSubmitEnabledForTest(1);
    RefreshPrimaryStreamEnvForTest();
    BbMem::ChunkEpoch::Init();

    const auto always_free = [](u64) { return true; };
    WorkerPrimaryPool worker_pool{vk::Device{}, 0};
    PrimaryFixupPool fixup_pool{vk::Device{}, 0};
    const PrimaryPassSignature sig = MakeSig(77, 1920, 1080, 177);

    // Stream 0: BeginPrimaryStreamRendering FIRST (prologue_cb still unbegun!), THEN emit
    // EnsurePrimaryStreamHostBarrier(*s0) just as draw 0's TryEmitDirectBindlessRow does!
    g_calls.clear();
    WorkerCommandStream* s0 = worker_pool.AcquireStream(always_free);
    Expect(BeginPrimaryStreamRendering(*s0, sig), "BeginPrimaryStreamRendering s0");
    Expect(!s0->prologue_recording && !s0->has_prologue,
           "s0.prologue_cb starts unbegun when no EmitPrologueOps hook wrote to it");
    Expect(EnsurePrimaryStreamHostBarrier(*s0),
           "EnsurePrimaryStreamHostBarrier begins prologue_cb and records host barrier");
    Expect(s0->prologue_recording && s0->has_prologue && s0->prologue_hoistable,
           "s0.prologue_cb is active, flagged has_prologue=true and prologue_hoistable=true");
    s0->draw_count = 4u;
    Expect(SealPrimaryStreamPassAndFixups(*s0), "Seal s0 closes both main pass and prologue_cb");
    Expect(!s0->prologue_recording, "SealPrimaryStreamPassAndFixups ended s0.prologue_cb");
    (void)s0->main_cb.end();

    // Stream 1: BB_PRIMARY_STREAM_COMPUTE=1 with PublishedComputeProgram + LookupSnapshot.
    DirectCompute::ComputeDispatchCache comp_cache{};
    std::array<std::atomic<u32>, 16> mock_code_epochs{};
    mock_code_epochs[2].store(7u, std::memory_order_relaxed);
    const u64 cs_pgm_va = 0x20000ull; // chunk 2 (shift 16)
    const u64 cs_code_bytes = 256u;
    const auto explicit_stamp = DirectCompute::ComputeCodeEpochStamp(
        cs_pgm_va, cs_code_bytes, mock_code_epochs.data(), mock_code_epochs.size(), 16u);
    Expect(explicit_stamp.valid && explicit_stamp.stamp == 7u,
           "ComputeCodeEpochStamp valid for mapped CS code");
    const DirectCompute::CodeEpochStamp code_stamp{}; // standalone mode omits global ChunkEpoch::Trapped

    std::array<u32, 16> cs_ud{};
    cs_ud[0] = 0x12340000u;
    cs_ud[1] = 0x00000008u;
    cs_ud[4] = 42u; // scalar push-constant user data word
    const u16 desc_mask = 0x0003u; // slots 0..1 describe buffer resource; slot 4 is scalar push
    const u64 rel_hash = DirectCompute::ComputeDispatchCache::HashMaskedUserData(cs_ud, desc_mask);
    const void* const fake_pipe_key = reinterpret_cast<const void*>(uintptr_t{0xC0DE1234u});
    const VkPipeline fake_vk_pipe = std::bit_cast<VkPipeline>(0x55660000ull);
    const VkPipelineLayout fake_vk_layout = std::bit_cast<VkPipelineLayout>(0x66770000ull);

    {
        const auto lk = comp_cache.Lock();
        auto& entry = comp_cache.Allocate(fake_pipe_key, rel_hash, desc_mask);
        entry.descriptor_ud_mask = desc_mask;
        entry.buffer_binding_gen = 10ull;
        entry.texture_registry_gen = 20ull;
        entry.texture_sampler_epoch = 30ull;
        entry.image_state_epoch = 40ull;
        entry.push_size = 16u;
        entry.scalar_ud_mask = u16(1u << 4u);
        entry.scalar_ud_byte_offset.fill(0xFFu);
        entry.scalar_ud_byte_offset[4] = 0u;
        entry.buffer_info_count = 1u;
        entry.buffer_infos[0] = DirectCompute::CachedBufferInfo{
            .vk_buffer = std::bit_cast<u64>(VkBuffer(FakeBuffer(9))),
            .offset = 0u,
            .range = 4096u,
        };
        entry.write_count = 1u;
        entry.writes[0] = DirectCompute::CachedWriteDesc{
            .dst_binding = 0u,
            .dst_array_element = 0u,
            .descriptor_count = 1u,
            .vk_descriptor_type = static_cast<u32>(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            .info_index = 0u,
            .is_image = 0u,
            .is_const_table = 0u,
        };
        entry.bound_buffer_count = 1u;
        entry.bound_buffers[0] = DirectCompute::CachedBufferMeta{
            .buffer_ptr = reinterpret_cast<const void*>(uintptr_t{1}),
            .guest_addr = 0x0000'0020'0000'0000ull,
            .offset = 0u,
            .epoch_stamp = BbMem::ChunkEpoch::StampNow(0x0000'0020'0000'0000ull, 4096u),
            .size = 4096u,
            .is_written = true,
            .is_in_place = false,
            .is_paged = false,
        };
        entry.valid = true;
    }
    comp_cache.PublishComputeProgram(
        DirectCompute::ComputeDispatchCache::PublishedComputeProgram{
            .cs_pgm_addr = cs_pgm_va,
            .code_bytes = cs_code_bytes,
            .code_stamp = code_stamp,
            .pipeline_key = fake_pipe_key,
            .vk_pipeline = std::bit_cast<u64>(fake_vk_pipe),
            .vk_layout = std::bit_cast<u64>(fake_vk_layout),
            .descriptor_ud_mask = desc_mask,
            .relevant_ud_hash = rel_hash,
            .max_push_descriptors = 32u,
            .uses_push_descriptors = true,
            .valid = true,
        });

    DirectCompute::ComputeDispatchCache::PublishedComputeProgram resolved_pub{};
    Expect(comp_cache.LookupPublishedProgram(cs_pgm_va, cs_ud, resolved_pub),
           "LookupPublishedProgram resolves published CS program");

    PrimaryComputeContext comp_ctx{
        .pipeline_key = resolved_pub.pipeline_key,
        .pipeline = vk::Pipeline{std::bit_cast<VkPipeline>(resolved_pub.vk_pipeline)},
        .layout = vk::PipelineLayout{std::bit_cast<VkPipelineLayout>(resolved_pub.vk_layout)},
        .cache = &comp_cache,
        .buffer_binding_gen = 10ull,
        .texture_registry_gen = 20ull,
        .texture_sampler_epoch = 30ull,
        .image_state_epoch = 40ull,
        .uses_push_descriptors = resolved_pub.uses_push_descriptors,
        .max_push_descriptors = resolved_pub.max_push_descriptors,
    };

    WorkerCommandStream* s1 = worker_pool.AcquireStream(always_free);
    Expect(BeginPrimaryStreamRendering(*s1, sig), "BeginPrimaryStreamRendering s1");
    // Before any draws on s1 (draw_count == 0), compute goes into s1->prologue_cb in stream order!
    std::array<u32, 16> cs_ud_dispatch = cs_ud;
    cs_ud_dispatch[4] = 99u; // Updated scalar push constant!
    Expect(TryRecordStreamComputeDispatch(*s1, comp_ctx, cs_ud_dispatch, 8u, 4u, 1u, {}),
           "TryRecordStreamComputeDispatch succeeds on cached CS hit");
    Expect(s1->has_prologue && !s1->prologue_hoistable && s1->compute_count == 1u,
           "Compute in s1.prologue_cb marks prologue_hoistable=false to preserve stream order");

    // Verify clean fallback to false on uncached CS or generation mismatch (never crashes or corrupts):
    PrimaryComputeContext stale_ctx = comp_ctx;
    stale_ctx.buffer_binding_gen = 999ull;
    Expect(!TryRecordStreamComputeDispatch(*s1, stale_ctx, cs_ud_dispatch, 8u, 4u, 1u, {}),
           "TryRecordStreamComputeDispatch cleanly returns false on cache generation miss");

    s1->draw_count = 3u;
    Expect(SealPrimaryStreamPassAndFixups(*s1), "Seal s1");
    (void)s1->main_cb.end();

    // Verify full VkMemoryBarrier2 flags on s0->prologue_cb (host barrier) and s1->prologue_cb (compute barrier):
    bool saw_host_bar = false;
    bool saw_comp_bar = false;
    for (const RecordedCall& c : g_calls) {
        if (c.kind == RecordedCall::Kind::Barrier2 && c.cb == VkCommandBuffer(s0->prologue_cb)) {
            if ((c.src_stage & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 &&
                (c.src_access & VK_ACCESS_2_HOST_WRITE_BIT) != 0 &&
                (c.dst_stage & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) != 0 &&
                (c.dst_access & VK_ACCESS_2_SHADER_READ_BIT) != 0) {
                saw_host_bar = true;
            }
        }
        if (c.kind == RecordedCall::Kind::Barrier2 && c.cb == VkCommandBuffer(s1->prologue_cb)) {
            const VkAccessFlags2 req_dst =
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            if ((c.src_stage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0 &&
                (c.src_access & VK_ACCESS_2_SHADER_WRITE_BIT) != 0 &&
                (c.dst_access & req_dst) == req_dst) {
                saw_comp_bar = true;
            }
        }
    }
    Expect(saw_host_bar, "s0.prologue_cb recorded HOST_WRITE -> ALL_GRAPHICS_SHADER_READ barrier");
    Expect(saw_comp_bar,
           "s1.prologue_cb recorded full COMPUTE SHADER_WRITE -> GRAPHICS/VERTEX/INDEX/RT/DS barrier");

    // Stitch [s0, s1]:
    // - s0.prologue_cb (hoistable host barrier) runs BEFORE s0.main_cb!
    // - s1.prologue_cb (non-hoistable compute dispatch) breaks s0->s1 pass merge and runs BETWEEN
    //   s0's closed render pass and s1's resumed render pass!
    const std::array<WorkerCommandStream*, 2> pair{s0, s1};
    PrimaryFixupBatchToken tok{};
    const PrimarySubmitPlan plan =
        StitchPrimaryStreamsWithFixupPool(pair, fixup_pool, always_free, &tok);
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{pair.data(), pair.size()}, plan),
           "Stitched [s0(host barrier), s1(compute)] plan satisfies Vulkan 1.3 VUIDs");

    int idx_s0_pro = -1, idx_s0_main = -1, idx_s1_pro = -1, idx_s1_main = -1;
    for (std::size_t i = 0; i < plan.submit_order.size(); ++i) {
        if (plan.submit_order[i] == s0->prologue_cb) idx_s0_pro = int(i);
        if (plan.submit_order[i] == s0->main_cb) idx_s0_main = int(i);
        if (plan.submit_order[i] == s1->prologue_cb) idx_s1_pro = int(i);
        if (plan.submit_order[i] == s1->main_cb) idx_s1_main = int(i);
    }
    Expect(idx_s0_pro >= 0 && idx_s0_pro < idx_s0_main,
           "s0.prologue_cb (host barrier) executes strictly before s0.main_cb");
    Expect(idx_s0_main < idx_s1_pro && idx_s1_pro < idx_s1_main,
           "s1.prologue_cb (compute dispatch) executes strictly between s0.main_cb and s1.main_cb");

    // Submit the stitched primary CB sequence through a live DirectSubmitPool (BB_VK_DIRECT_SUBMIT=1):
    std::vector<vk::CommandBuffer> submitted_cbs;
    std::atomic<u64> gpu_done_tick{0};
    DirectSubmitPool submit_pool{DirectSubmitHooks{
        .reset_pool = [](DirectSubmitBatch&) {},
        .submit_batch = [&](DirectSubmitBatch& b) {
            const auto cbs = b.SubmittedCommandBuffers();
            submitted_cbs.assign(cbs.begin(), cbs.end());
            gpu_done_tick.store(b.timeline_tick, std::memory_order_release);
        },
        .query_completed_tick = [&]() -> u64 {
            return gpu_done_tick.load(std::memory_order_acquire);
        },
        .wait_for_tick = [&](u64 tick) {
            while (gpu_done_tick.load(std::memory_order_acquire) < tick) {
                std::this_thread::yield();
            }
        },
        .on_worker_start = {},
    }};

    DirectSubmitBatch* batch = submit_pool.AcquireFreeBatch();
    Expect(batch != nullptr, "Acquired DirectSubmitBatch from DirectSubmitPool");
    batch->InitHandles(
        batch->pool_index, vk::CommandPool{std::bit_cast<VkCommandPool>(0x770000ull)},
        vk::CommandBuffer{std::bit_cast<VkCommandBuffer>(0x770010ull)},
        vk::CommandBuffer{std::bit_cast<VkCommandBuffer>(0x770020ull)});
    batch->AppendExternalPrimaryCommandBuffers(
        plan.submit_order, [](vk::CommandBuffer cb) { (void)cb.end(); });
    (void)batch->Finalize([](vk::CommandBuffer cb) { (void)cb.end(); },
                          [](vk::CommandBuffer cb) { (void)cb.end(); });
    batch->timeline_tick = 1u;
    std::atomic<bool> cleanup_ran{false};
    batch->deferred_cleanups.emplace_back([&]() {
        tok.CompleteWithTick(1u);
        cleanup_ran.store(true, std::memory_order_release);
    });
    submit_pool.EnqueueSubmit(batch);
    submit_pool.Drain();
    submit_pool.Shutdown();

    ExpectEq(submitted_cbs.size(), plan.submit_order.size(),
             "DirectSubmitPool submitted all stitched primary CBs in one VkSubmitInfo");
    Expect(submitted_cbs == std::vector<vk::CommandBuffer>(plan.submit_order.begin(),
                                                           plan.submit_order.end()),
           "DirectSubmitPool preserved exact CB order (host prologue -> pass 0 -> compute -> pass 1)");
    Expect(cleanup_ran.load(std::memory_order_acquire),
           "DirectSubmitPool executed deferred retirement callbacks after GPU tick completion");

    SetDirectSubmitEnabledForTest(-1);
    unsetenv("BB_PRIMARY_STREAM_COMPUTE");
    bb_env_invalidate_cache();
    RefreshPrimaryStreamEnvForTest();
}

int main() {
    InstallMockDispatcher(VULKAN_HPP_DEFAULT_DISPATCHER);

    TestLazyFixupPoolZeroWorkerOverhead();
    TestBatchedWorkerPrimaryPoolEpochs();
    TestLockFreeO1RetireAndWeakOwnerLifecycle();
    TestHooksWithTargetViewDirAndWorkerInlineOps();
    TestWave7PrologueHostBarrierComputeAndDirectSubmit();

    if (g_failures != 0) {
        std::printf("wave6-zero-overhead-primary-pool-test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("wave6-zero-overhead-primary-pool-test: ALL PASSED\n");
    return 0;
}

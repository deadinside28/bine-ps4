// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 5 Task 3 unit tests: parallel primary WorkerCommandStream stitching via Vulkan 1.3
// VK_RENDERING_SUSPENDING_BIT / VK_RENDERING_RESUMING_BIT, RADV cb_mip guard, prologue hoisting,
// closed-pass VUID invariants, opt-in env defaults, WorkerPrimaryPool reuse, and direct compute.

#include "render/worker_command_stream.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

vk::CommandBuffer FakeCb(std::uintptr_t id) noexcept {
    return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(0xCA000000ull + id * 0x10ull)};
}

vk::Image FakeImage(std::uint64_t id) noexcept {
    return vk::Image{std::bit_cast<VkImage>(0x1A000000ull + id * 0x10ull)};
}

vk::ImageView FakeView(std::uint64_t id) noexcept {
    return vk::ImageView{std::bit_cast<VkImageView>(0x2B000000ull + id * 0x10ull)};
}

vk::Pipeline FakePipeline(std::uint64_t id) noexcept {
    return vk::Pipeline{std::bit_cast<VkPipeline>(0x3C000000ull + id * 0x10ull)};
}

vk::PipelineLayout FakeLayout(std::uint64_t id) noexcept {
    return vk::PipelineLayout{std::bit_cast<VkPipelineLayout>(0x4D000000ull + id * 0x10ull)};
}

PrimaryPassSignature MakeColorDepthSig(u64 color_view_id, u32 width = 1920, u32 height = 1080,
                                       u32 color_mip = 0, u64 depth_view_id = 100,
                                       u32 depth_mip = 0) noexcept {
    PrimaryPassSignature sig{};
    sig.color_count = 1;
    sig.colors[0] = PrimaryAttachmentDesc{
        .image = FakeImage(color_view_id),
        .image_view = FakeView(color_view_id),
        .format = vk::Format::eR16G16B16A16Sfloat,
        .layout = vk::ImageLayout::eColorAttachmentOptimal,
        .width = width,
        .height = height,
        .num_samples = 1,
        .base_mip_level = color_mip,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    };
    if (depth_view_id != 0) {
        sig.has_depth = true;
        sig.depth = PrimaryAttachmentDesc{
            .image = FakeImage(depth_view_id),
            .image_view = FakeView(depth_view_id),
            .format = vk::Format::eD32SfloatS8Uint,
            .layout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .width = width,
            .height = height,
            .num_samples = 1,
            .base_mip_level = depth_mip,
            .layer_count = 1,
            .is_depth = true,
            .has_stencil = true,
        };
    }
    sig.render_area = vk::Rect2D{.offset = {0, 0}, .extent = {width, height}};
    return sig;
}

WorkerCommandStream MakeStream(std::size_t idx, const PrimaryPassSignature& sig,
                               bool resuming = true, bool suspending = true,
                               bool has_prologue = false) noexcept {
    const std::uintptr_t base = (idx + 1u) * 10u;
    WorkerCommandStream s{};
    s.prologue_cb = FakeCb(base + 1u);
    s.resume_fixup_cb = FakeCb(base + 2u);
    s.main_cb = FakeCb(base + 3u);
    s.suspend_fixup_cb = FakeCb(base + 4u);
    s.has_prologue = has_prologue;
    s.starts_resuming = resuming;
    s.ends_suspending = suspending;
    s.open_sig = sig;
    s.close_sig = sig;
    s.draw_count = 16;
    return s;
}

// ---------------------------------------------------------------------------
// Mock Vulkan dynamic dispatcher for testing fixups, pool resets & compute CBs
// without a physical GPU or Vulkan loader.
// ---------------------------------------------------------------------------
struct RecordedVkCall {
    enum class Kind : u8 {
        BeginCb,
        EndCb,
        BeginRendering,
        EndRendering,
        PushConstants,
        PushDescriptors,
        BindPipeline,
        Dispatch,
        Barrier2,
        ResetPool,
    };
    Kind kind{};
    VkCommandBuffer cb = nullptr;
    VkRenderingFlags rendering_flags = 0;
    VkAttachmentLoadOp color0_load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentStoreOp color0_store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkAttachmentLoadOp depth_load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentStoreOp depth_store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    u32 color_count = 0;
    bool has_depth = false;
    bool has_stencil = false;
    u32 dim_x = 0;
    u32 dim_y = 0;
    u32 dim_z = 0;
    VkPipelineStageFlags2 barrier_dst_stage = 0;
};

std::vector<RecordedVkCall> g_vk_calls;

VKAPI_ATTR VkResult VKAPI_CALL MockBeginCommandBuffer(VkCommandBuffer commandBuffer,
                                                      const VkCommandBufferBeginInfo*) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::BeginCb, .cb = commandBuffer});
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockEndCommandBuffer(VkCommandBuffer commandBuffer) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::EndCb, .cb = commandBuffer});
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockCmdBeginRendering(VkCommandBuffer commandBuffer,
                                                 const VkRenderingInfo* pRenderingInfo) {
    RecordedVkCall call{};
    call.kind = RecordedVkCall::Kind::BeginRendering;
    call.cb = commandBuffer;
    if (pRenderingInfo != nullptr) {
        call.rendering_flags = pRenderingInfo->flags;
        call.color_count = pRenderingInfo->colorAttachmentCount;
        if (pRenderingInfo->colorAttachmentCount > 0 &&
            pRenderingInfo->pColorAttachments != nullptr) {
            call.color0_load = pRenderingInfo->pColorAttachments[0].loadOp;
            call.color0_store = pRenderingInfo->pColorAttachments[0].storeOp;
        }
        if (pRenderingInfo->pDepthAttachment != nullptr) {
            call.has_depth = true;
            call.depth_load = pRenderingInfo->pDepthAttachment->loadOp;
            call.depth_store = pRenderingInfo->pDepthAttachment->storeOp;
        }
        if (pRenderingInfo->pStencilAttachment != nullptr) {
            call.has_stencil = true;
        }
    }
    g_vk_calls.push_back(call);
}

VKAPI_ATTR void VKAPI_CALL MockCmdEndRendering(VkCommandBuffer commandBuffer) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::EndRendering, .cb = commandBuffer});
}

VKAPI_ATTR void VKAPI_CALL MockCmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout,
                                                VkShaderStageFlags, uint32_t, uint32_t,
                                                const void*) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::PushConstants, .cb = commandBuffer});
}

VKAPI_ATTR void VKAPI_CALL MockCmdPushDescriptorSetKHR(VkCommandBuffer commandBuffer,
                                                       VkPipelineBindPoint, VkPipelineLayout,
                                                       uint32_t, uint32_t,
                                                       const VkWriteDescriptorSet*) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::PushDescriptors, .cb = commandBuffer});
}

VKAPI_ATTR void VKAPI_CALL MockCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint,
                                               VkPipeline) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::BindPipeline, .cb = commandBuffer});
}

VKAPI_ATTR void VKAPI_CALL MockCmdDispatch(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y,
                                           uint32_t z) {
    g_vk_calls.push_back(
        {.kind = RecordedVkCall::Kind::Dispatch, .cb = commandBuffer, .dim_x = x, .dim_y = y, .dim_z = z});
}

VKAPI_ATTR void VKAPI_CALL MockCmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                                                   const VkDependencyInfo* pDependencyInfo) {
    VkPipelineStageFlags2 dst_stage = 0;
    if (pDependencyInfo != nullptr && pDependencyInfo->memoryBarrierCount > 0 &&
        pDependencyInfo->pMemoryBarriers != nullptr) {
        dst_stage = pDependencyInfo->pMemoryBarriers[0].dstStageMask;
    }
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::Barrier2,
                          .cb = commandBuffer,
                          .barrier_dst_stage = dst_stage});
}

VKAPI_ATTR VkResult VKAPI_CALL MockResetCommandPool(VkDevice, VkCommandPool, VkCommandPoolResetFlags) {
    g_vk_calls.push_back({.kind = RecordedVkCall::Kind::ResetPool});
    return VK_SUCCESS;
}

void InstallMockVkDispatcher() {
    auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
    d.vkBeginCommandBuffer = &MockBeginCommandBuffer;
    d.vkEndCommandBuffer = &MockEndCommandBuffer;
    d.vkCmdBeginRendering = &MockCmdBeginRendering;
    d.vkCmdEndRendering = &MockCmdEndRendering;
    d.vkCmdPushConstants = &MockCmdPushConstants;
    d.vkCmdPushDescriptorSetKHR = &MockCmdPushDescriptorSetKHR;
    d.vkCmdBindPipeline = &MockCmdBindPipeline;
    d.vkCmdDispatch = &MockCmdDispatch;
    d.vkCmdPipelineBarrier2 = &MockCmdPipelineBarrier2;
    d.vkResetCommandPool = &MockResetCommandPool;
}

// 1. Compatible streams merge (4 streams -> 6 CBs, merged_boundaries = 3, fixup_cbs_elided = 6)
void TestMergeFourCompatibleStreams() {
    const PrimaryPassSignature sig = MakeColorDepthSig(1, 1920, 1080, 0, 100, 0);
    Expect(sig.RadvFastMergeEligible(), "mip-0 signature must be RADV fast-merge eligible");

    WorkerCommandStream s0 = MakeStream(0, sig);
    WorkerCommandStream s1 = MakeStream(1, sig);
    WorkerCommandStream s2 = MakeStream(2, sig);
    WorkerCommandStream s3 = MakeStream(3, sig);
    const std::array<WorkerCommandStream*, 4> list{&s0, &s1, &s2, &s3};

    const PrimarySubmitPlan plan = StitchPrimaryStreams(list);
    ExpectEq(plan.merged_boundaries, 3u, "4 compatible streams must merge 3 boundaries");
    ExpectEq(plan.fixup_cbs_elided, 6u, "4 compatible streams must elide 6 fixup CBs");
    ExpectEq(plan.fixup_cbs_used, 2u, "4 compatible streams must use only outer 2 fixup CBs");
    ExpectEq(plan.submit_order.size(), 6u, "submit_order size for 4 merged streams");
    if (plan.submit_order.size() == 6u) {
        Expect(plan.submit_order[0] == s0.resume_fixup_cb, "order[0] == s0.resume_fixup_cb");
        Expect(plan.submit_order[1] == s0.main_cb, "order[1] == s0.main_cb");
        Expect(plan.submit_order[2] == s1.main_cb, "order[2] == s1.main_cb");
        Expect(plan.submit_order[3] == s2.main_cb, "order[3] == s2.main_cb");
        Expect(plan.submit_order[4] == s3.main_cb, "order[4] == s3.main_cb");
        Expect(plan.submit_order[5] == s3.suspend_fixup_cb, "order[5] == s3.suspend_fixup_cb");
    }
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{list.data(), list.size()}, plan),
           "4-stream merged plan must satisfy Vulkan 1.3 VUIDs");
}

// 2. Render-target switch between s1 and s2
void TestRenderTargetChangeBetweenS1AndS2() {
    const PrimaryPassSignature sig_a = MakeColorDepthSig(1, 1920, 1080, 0, 100, 0);
    const PrimaryPassSignature sig_b = MakeColorDepthSig(2, 1280, 720, 0, 101, 0);
    Expect(!sig_a.CompatibleForSuspendResume(sig_b), "distinct RTs must not be compatible");

    WorkerCommandStream s0 = MakeStream(0, sig_a);
    WorkerCommandStream s1 = MakeStream(1, sig_a);
    WorkerCommandStream s2 = MakeStream(2, sig_b);
    WorkerCommandStream s3 = MakeStream(3, sig_b);
    const std::array<WorkerCommandStream*, 4> list{&s0, &s1, &s2, &s3};

    const PrimarySubmitPlan plan = StitchPrimaryStreams(list);
    ExpectEq(plan.merged_boundaries, 2u, "s0->s1 and s2->s3 must remain merged");
    ExpectEq(plan.fixup_cbs_elided, 4u, "4 fixups elided across s0->s1 and s2->s3");
    ExpectEq(plan.fixup_cbs_used, 4u, "fixups inserted at start, s1->s2 boundary, and end");
    ExpectEq(plan.submit_order.size(), 8u, "submit_order size with 1 RT switch");
    if (plan.submit_order.size() == 8u) {
        Expect(plan.submit_order[0] == s0.resume_fixup_cb, "rt-switch order[0]");
        Expect(plan.submit_order[1] == s0.main_cb, "rt-switch order[1]");
        Expect(plan.submit_order[2] == s1.main_cb, "rt-switch order[2] (s0->s1 merged)");
        Expect(plan.submit_order[3] == s1.suspend_fixup_cb, "rt-switch order[3] == s1.suspend");
        Expect(plan.submit_order[4] == s2.resume_fixup_cb, "rt-switch order[4] == s2.resume");
        Expect(plan.submit_order[5] == s2.main_cb, "rt-switch order[5]");
        Expect(plan.submit_order[6] == s3.main_cb, "rt-switch order[6] (s2->s3 merged)");
        Expect(plan.submit_order[7] == s3.suspend_fixup_cb, "rt-switch order[7]");
    }
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{list.data(), list.size()}, plan),
           "RT-switch plan must satisfy Vulkan 1.3 VUIDs");
}

// 3. RADV cb_mip > 0 protection (radv_cmd_buffer.c:11363)
void TestRadvBaseMipLevelGuard() {
    const PrimaryPassSignature mip1_color = MakeColorDepthSig(1, 960, 540, /*color_mip=*/1, 100, 0);
    const PrimaryPassSignature mip1_depth = MakeColorDepthSig(1, 960, 540, 0, 100, /*depth_mip=*/1);
    PrimaryPassSignature null_view = MakeColorDepthSig(1, 960, 540, 0, 0, 0);
    null_view.colors[0].image_view = vk::ImageView{};

    Expect(!mip1_color.RadvFastMergeEligible(), "color base_mip_level=1 must return false");
    Expect(!mip1_depth.RadvFastMergeEligible(), "depth base_mip_level=1 must return false");
    Expect(!null_view.RadvFastMergeEligible(), "null image_view must return false");

    // Even if synthetic streams mark starts_resuming/ends_suspending on mip=1, StitchPrimaryStreams
    // must refuse fast-merge and insert fixup CBs on every boundary.
    WorkerCommandStream s0 = MakeStream(0, mip1_color);
    WorkerCommandStream s1 = MakeStream(1, mip1_color);
    const std::array<WorkerCommandStream*, 2> list{&s0, &s1};

    const PrimarySubmitPlan plan = StitchPrimaryStreams(list);
    ExpectEq(plan.merged_boundaries, 0u, "mip=1 streams must NOT fast-merge");
    ExpectEq(plan.fixup_cbs_elided, 0u, "mip=1 streams must elide 0 fixups");
    ExpectEq(plan.fixup_cbs_used, 4u, "mip=1 streams must insert fixups on boundary");
    ExpectEq(plan.submit_order.size(), 6u, "mip=1 2-stream submit_order size");
    if (plan.submit_order.size() == 6u) {
        Expect(plan.submit_order[0] == s0.resume_fixup_cb, "mip=1 order[0]");
        Expect(plan.submit_order[1] == s0.main_cb, "mip=1 order[1]");
        Expect(plan.submit_order[2] == s0.suspend_fixup_cb, "mip=1 order[2] == s0.suspend_fixup");
        Expect(plan.submit_order[3] == s1.resume_fixup_cb, "mip=1 order[3] == s1.resume_fixup");
        Expect(plan.submit_order[4] == s1.main_cb, "mip=1 order[4]");
        Expect(plan.submit_order[5] == s1.suspend_fixup_cb, "mip=1 order[5]");
    }
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{list.data(), list.size()}, plan),
           "mip=1 unmerged plan must satisfy Vulkan 1.3 VUIDs");

    // Also verify BeginPrimaryStreamRendering clears starts_resuming / ends_suspending on mip=1:
    g_vk_calls.clear();
    WorkerCommandStream recorded = MakeStream(10, mip1_color);
    Expect(BeginPrimaryStreamRendering(recorded, mip1_color), "BeginPrimaryStreamRendering mip=1");
    Expect(!recorded.starts_resuming, "mip=1 stream must not set starts_resuming");
    Expect(!recorded.ends_suspending, "mip=1 stream must not set ends_suspending");
    Expect(SealPrimaryStreamPassAndFixups(recorded), "SealPrimaryStreamPassAndFixups mip=1");
}

// 4. Prologue hoisting & boundary closing (never inside open SUSPENDING -> RESUMING)
void TestPrologueOrderingAndHoisting() {
    const PrimaryPassSignature sig = MakeColorDepthSig(5, 1920, 1080, 0, 105, 0);

    // 4a: s0 has prologue_cb (goes strictly before s0.resume_fixup_cb), and s1 has prologue_cb
    // (closes s0 via s0.suspend_fixup_cb before s1.prologue_cb, then reopens via s1.resume_fixup_cb).
    WorkerCommandStream s0 = MakeStream(0, sig, true, true, /*has_prologue=*/true);
    WorkerCommandStream s1 = MakeStream(1, sig, true, true, /*has_prologue=*/true);
    WorkerCommandStream s2 = MakeStream(2, sig, true, true, /*has_prologue=*/false);
    const std::array<WorkerCommandStream*, 3> list{&s0, &s1, &s2};

    const PrimarySubmitPlan plan = StitchPrimaryStreams(list);
    ExpectEq(plan.merged_boundaries, 1u, "s1->s2 merges while s0->s1 closes for s1.prologue");
    ExpectEq(plan.submit_order.size(), 9u, "prologue ordering submit_order size");
    if (plan.submit_order.size() == 9u) {
        Expect(plan.submit_order[0] == s0.prologue_cb, "s0.prologue strictly before s0.resume_fixup");
        Expect(plan.submit_order[1] == s0.resume_fixup_cb, "s0.resume_fixup after s0.prologue");
        Expect(plan.submit_order[2] == s0.main_cb, "s0.main");
        Expect(plan.submit_order[3] == s0.suspend_fixup_cb, "s0 closed via s0.suspend_fixup before s1.prologue");
        Expect(plan.submit_order[4] == s1.prologue_cb, "s1.prologue outside suspended pass");
        Expect(plan.submit_order[5] == s1.resume_fixup_cb, "s1.resume_fixup after s1.prologue");
        Expect(plan.submit_order[6] == s1.main_cb, "s1.main");
        Expect(plan.submit_order[7] == s2.main_cb, "s2.main merged with s1");
        Expect(plan.submit_order[8] == s2.suspend_fixup_cb, "s2.suspend_fixup closes pass");
    }
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{list.data(), list.size()}, plan),
           "prologue boundary plan must satisfy Vulkan 1.3 VUIDs");

    // 4b: Explicit hazard-free prologue (`prologue_hoistable = true`) on s1 hoists ahead of s0's
    // chain opening without breaking the s0 -> s1 merge!
    WorkerCommandStream h0 = MakeStream(10, sig, true, true, /*has_prologue=*/true);
    WorkerCommandStream h1 = MakeStream(11, sig, true, true, /*has_prologue=*/true);
    h1.prologue_hoistable = true;
    const std::array<WorkerCommandStream*, 2> hoist_list{&h0, &h1};
    const PrimarySubmitPlan hoist_plan = StitchPrimaryStreams(hoist_list);
    ExpectEq(hoist_plan.merged_boundaries, 1u, "hoistable prologue preserves s0->s1 merge");
    ExpectEq(hoist_plan.fixup_cbs_elided, 2u, "hoistable prologue elides 2 fixups");
    ExpectEq(hoist_plan.submit_order.size(), 6u, "hoistable prologue submit_order size");
    if (hoist_plan.submit_order.size() == 6u) {
        Expect(hoist_plan.submit_order[0] == h0.prologue_cb, "hoist order[0] == h0.prologue");
        Expect(hoist_plan.submit_order[1] == h1.prologue_cb, "hoist order[1] == h1.prologue");
        Expect(hoist_plan.submit_order[2] == h0.resume_fixup_cb, "hoist order[2] == h0.resume_fixup");
        Expect(hoist_plan.submit_order[3] == h0.main_cb, "hoist order[3] == h0.main");
        Expect(hoist_plan.submit_order[4] == h1.main_cb, "hoist order[4] == h1.main");
        Expect(hoist_plan.submit_order[5] == h1.suspend_fixup_cb, "hoist order[5] == h1.suspend_fixup");
    }
    Expect(ValidatePrimarySubmitPlanVuid(
               std::span<const WorkerCommandStream* const>{hoist_list.data(), hoist_list.size()},
               hoist_plan),
           "hoisted prologue plan must satisfy Vulkan 1.3 VUIDs");
}

// 5. Closed-pass VUID guarantee across edge cases & 500 randomized stream sequences
void TestClosedPassVuidGuarantee() {
    // Empty sequence
    {
        const PrimarySubmitPlan empty_plan =
            StitchPrimaryStreams(std::span<const WorkerCommandStream* const>{});
        Expect(empty_plan.submit_order.empty(), "empty input produces empty plan");
        Expect(ValidatePrimarySubmitPlanVuid({}, empty_plan), "empty plan VUID valid");
    }

    // Pre-open initial pass with empty streams must still close via initial_pass.suspend_fixup_cb!
    {
        const PrimaryPassSignature sig = MakeColorDepthSig(7, 1920, 1080, 0, 107, 0);
        const PrimaryInitialPassState init{
            .active = true,
            .sig = sig,
            .suspend_fixup_cb = FakeCb(999),
        };
        const PrimarySubmitPlan plan =
            StitchPrimaryStreams(std::span<const WorkerCommandStream* const>{}, init);
        ExpectEq(plan.submit_order.size(), 1u, "pre-open pass with 0 streams emits suspend fixup");
        Expect(plan.submit_order[0] == init.suspend_fixup_cb, "pre-open pass closed");
        Expect(ValidatePrimarySubmitPlanVuid({}, plan, init), "pre-open empty plan VUID valid");
    }

    // 500 randomized sequences of 1..12 streams with random RT signatures, mips, prologues, and
    // suspend/resume flags: every generated plan must pass ValidatePrimarySubmitPlanVuid.
    std::mt19937 rng{0x5735BEEFu};
    const std::array<PrimaryPassSignature, 4> sigs{
        MakeColorDepthSig(1, 1920, 1080, 0, 100, 0),
        MakeColorDepthSig(2, 1920, 1080, 0, 100, 0),
        MakeColorDepthSig(3, 960, 540, 1, 101, 0),
        MakeColorDepthSig(4, 2048, 2048, 0, 102, 0),
    };

    for (u32 iter = 0; iter < 500; ++iter) {
        const u32 count = 1u + (rng() % 12u);
        std::vector<WorkerCommandStream> owned(count);
        std::vector<const WorkerCommandStream*> ptrs(count);
        for (u32 i = 0; i < count; ++i) {
            const auto& open_s = sigs[rng() % sigs.size()];
            const auto& close_s = (rng() % 4u == 0u) ? sigs[rng() % sigs.size()] : open_s;
            const bool res = (rng() % 5u) != 0u;
            const bool sus = (rng() % 5u) != 0u;
            const bool prol = (rng() % 3u) == 0u;
            owned[i] = MakeStream(i + 1u, open_s, res, sus, prol);
            owned[i].close_sig = close_s;
            owned[i].prologue_hoistable = prol && ((rng() % 2u) == 0u);
            ptrs[i] = &owned[i];
        }
        PrimaryInitialPassState init{};
        if ((rng() % 4u) == 0u) {
            init.active = true;
            init.sig = sigs[rng() % sigs.size()];
            init.suspend_fixup_cb = FakeCb(5000u + iter);
        }
        const PrimarySubmitPlan plan = StitchPrimaryStreams(ptrs, init);
        if (!ValidatePrimarySubmitPlanVuid(ptrs, plan, init)) {
            Expect(false, "randomized stream sequence violated VUID closed-pass / prologue invariant");
            break;
        }
    }
}

// 6. Opt-in defaults BB_PRIMARY_WORKER_STREAMS=0 and BB_PRIMARY_STREAM_COMPUTE=0
void TestOptInEnvironmentDefaults() {
    unsetenv("BB_PRIMARY_WORKER_STREAMS");
    unsetenv("BB_PRIMARY_STREAM_COMPUTE");
    RefreshPrimaryStreamEnvForTest();
    Expect(!PrimaryWorkerStreamsEnabled(), "BB_PRIMARY_WORKER_STREAMS must default to 0 (opt-in)");
    Expect(!PrimaryStreamComputeEnabled(), "BB_PRIMARY_STREAM_COMPUTE must default to 0 (opt-in)");

    setenv("BB_PRIMARY_WORKER_STREAMS", "1", 1);
    setenv("BB_PRIMARY_STREAM_COMPUTE", "1", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(PrimaryWorkerStreamsEnabled(), "BB_PRIMARY_WORKER_STREAMS=1 enables primary streams");
    Expect(PrimaryStreamComputeEnabled(), "BB_PRIMARY_STREAM_COMPUTE=1 enables stream compute");

    setenv("BB_PRIMARY_WORKER_STREAMS", "0", 1);
    setenv("BB_PRIMARY_STREAM_COMPUTE", "0", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(!PrimaryWorkerStreamsEnabled(), "BB_PRIMARY_WORKER_STREAMS=0 disables primary streams");
    Expect(!PrimaryStreamComputeEnabled(), "BB_PRIMARY_STREAM_COMPUTE=0 disables stream compute");

    unsetenv("BB_PRIMARY_WORKER_STREAMS");
    unsetenv("BB_PRIMARY_STREAM_COMPUTE");
    RefreshPrimaryStreamEnvForTest();
}

// 7. Fixup recording flags, WorkerPrimaryPool reuse, and direct compute in stream
void TestFixupsPoolAndStreamCompute() {
    const PrimaryPassSignature sig = MakeColorDepthSig(9, 1920, 1080, 0, 109, 0);

    // 7a: RecordResumeFixup & RecordSuspendFixup exact Vulkan flags
    g_vk_calls.clear();
    Expect(RecordResumeFixup(FakeCb(701), sig), "RecordResumeFixup succeeds");
    ExpectEq(g_vk_calls.size(), 4u, "RecordResumeFixup emits Begin, BeginRendering, EndRendering, End");
    if (g_vk_calls.size() == 4u) {
        ExpectEq(g_vk_calls[1].rendering_flags, VK_RENDERING_SUSPENDING_BIT,
                 "RecordResumeFixup must set VK_RENDERING_SUSPENDING_BIT");
        ExpectEq(u64(g_vk_calls[1].color0_load), u64(VK_ATTACHMENT_LOAD_OP_LOAD),
                 "RecordResumeFixup color loadOp == LOAD");
        ExpectEq(u64(g_vk_calls[1].color0_store), u64(VK_ATTACHMENT_STORE_OP_STORE),
                 "RecordResumeFixup color storeOp == STORE");
        ExpectEq(u64(g_vk_calls[1].depth_load), u64(VK_ATTACHMENT_LOAD_OP_LOAD),
                 "RecordResumeFixup depth loadOp == LOAD");
    }

    g_vk_calls.clear();
    Expect(RecordSuspendFixup(FakeCb(702), sig), "RecordSuspendFixup succeeds");
    ExpectEq(g_vk_calls.size(), 4u, "RecordSuspendFixup emits Begin, BeginRendering, EndRendering, End");
    if (g_vk_calls.size() == 4u) {
        ExpectEq(g_vk_calls[1].rendering_flags, VK_RENDERING_RESUMING_BIT,
                 "RecordSuspendFixup must set VK_RENDERING_RESUMING_BIT");
        ExpectEq(u64(g_vk_calls[1].color0_load), u64(VK_ATTACHMENT_LOAD_OP_LOAD),
                 "RecordSuspendFixup color loadOp == LOAD");
        ExpectEq(u64(g_vk_calls[1].color0_store), u64(VK_ATTACHMENT_STORE_OP_STORE),
                 "RecordSuspendFixup color storeOp == STORE");
    }

    // 7b: WorkerPrimaryPool heap reuse gated by retire_tick (0% discarded CBs)
    u64 completed_gpu_tick = 10;
    const auto is_free = [&](u64 tick) { return completed_gpu_tick >= tick; };
    WorkerPrimaryPool pool{vk::Device{}, 0};
    WorkerCommandStream* a = pool.AcquireStream(is_free);
    Expect(a != nullptr && bool(a->main_cb), "WorkerPrimaryPool allocates initial stream");
    ExpectEq(pool.TotalAllocatedStreams(), 1u, "1 stream allocated initially");

    std::thread gpu_retire_thread([&] { pool.RecycleStream(a, /*retire_tick=*/15); });
    gpu_retire_thread.join();

    // Tick 15 is still in flight (completed_gpu_tick == 10): pool must NOT reuse `a` early!
    WorkerCommandStream* b = pool.AcquireStream(is_free);
    Expect(b != nullptr && b != a, "busy retire_tick must allocate second stream instead of racing");
    ExpectEq(pool.TotalAllocatedStreams(), 2u, "2 streams allocated while first is in flight");

    // Advance GPU timeline past tick 15: next acquire must reset & reuse `a` without allocating #3!
    completed_gpu_tick = 15;
    WorkerCommandStream* reused = pool.AcquireStream(is_free);
    Expect(reused == a, "completed retire_tick must recycle stream on owner thread");
    ExpectEq(pool.TotalAllocatedStreams(), 2u, "no extra allocation once retired stream is free");
    Expect(pool.PoolResetCount() >= 1u, "reused stream resets pool on owner thread");
    Expect(pool.TryRecycleByMainCb(b->main_cb, 15), "TryRecycleByMainCb finds owned stream");

    // 7c: Direct compute in stream (BB_PRIMARY_STREAM_COMPUTE=1)
    setenv("BB_PRIMARY_WORKER_STREAMS", "1", 1);
    setenv("BB_PRIMARY_STREAM_COMPUTE", "1", 1);
    RefreshPrimaryStreamEnvForTest();

    DirectCompute::ComputeDispatchCache comp_cache{};
    const int dummy_pipe_obj = 42;
    std::array<u32, 16> cs_ud{};
    cs_ud[0] = 0x12345678u;
    cs_ud[1] = 64u;
    const u16 desc_mask = 0x0001u;
    const u64 rel_hash = DirectCompute::ComputeDispatchCache::HashMaskedUserData(cs_ud, desc_mask);
    auto& entry = comp_cache.Allocate(&dummy_pipe_obj, rel_hash, desc_mask);
    entry.descriptor_ud_mask = desc_mask;
    entry.scalar_ud_mask = 0x0002u;
    entry.scalar_ud_byte_offset.fill(0xFFu);
    entry.scalar_ud_byte_offset[1] = 0u;
    entry.push_size = 16u;
    entry.buffer_binding_gen = 7u;
    entry.texture_registry_gen = 3u;
    entry.texture_sampler_epoch = 5u;
    entry.buffer_info_count = 1u;
    entry.buffer_infos[0] = {.vk_buffer = 0x770000ull, .offset = 0, .range = 4096};
    entry.write_count = 1u;
    entry.writes[0] = {
        .dst_binding = 0,
        .dst_array_element = 0,
        .descriptor_count = 1,
        .vk_descriptor_type = static_cast<u32>(vk::DescriptorType::eStorageBuffer),
        .info_index = 0,
        .is_image = 0,
    };
    entry.valid = true;

    PrimaryComputeContext comp_ctx{
        .pipeline_key = &dummy_pipe_obj,
        .pipeline = FakePipeline(1),
        .layout = FakeLayout(1),
        .cache = &comp_cache,
        .buffer_binding_gen = 7u,
        .texture_registry_gen = 3u,
        .texture_sampler_epoch = 5u,
        .uses_push_descriptors = true,
        .max_push_descriptors = 32u,
    };

    // Hit without RAW hazard -> goes into prologue_cb!
    g_vk_calls.clear();
    Expect(BeginPrimaryStreamRendering(*reused, sig), "BeginPrimaryStreamRendering for compute");
    reused->draw_count = 4u;
    Expect(TryRecordStreamComputeDispatch(*reused, comp_ctx, cs_ud, 8u, 4u, 1u),
           "cached DISPATCH_DIRECT without RAW hazard records into prologue_cb");
    Expect(reused->has_prologue, "stream marks has_prologue=true");
    ExpectEq(reused->compute_count, 1u, "compute_count incremented to 1");

    // Miss (changed descriptor UD slot) -> returns false for clean CP fallback!
    std::array<u32, 16> miss_ud = cs_ud;
    miss_ud[0] = 0xDEAD0001u;
    Expect(!TryRecordStreamComputeDispatch(*reused, comp_ctx, miss_ud, 8u, 4u, 1u),
           "ComputeDispatchCache miss must return false for CP fallback");
    ExpectEq(reused->compute_count, 1u, "compute_count unchanged on cache miss");

    // Hit WITH RAW hazard on active colour RT view -> splits main_cb with COMPUTE_SHADER barrier!
    entry.image_info_count = 1u;
    entry.image_infos[0] = {
        .vk_sampler = 0,
        .vk_image_view = std::bit_cast<u64>(VkImageView(sig.colors[0].image_view)),
        .vk_image_layout = static_cast<u32>(vk::ImageLayout::eGeneral),
    };
    Expect(TryRecordStreamComputeDispatch(*reused, comp_ctx, cs_ud, 16u, 2u, 1u),
           "cached DISPATCH_DIRECT with RT RAW hazard splits main_cb cleanly");
    ExpectEq(reused->compute_count, 2u, "compute_count incremented to 2");
    Expect(SealPrimaryStreamPassAndFixups(*reused), "SealPrimaryStreamPassAndFixups after compute");

    const std::array<const WorkerCommandStream*, 1> single_comp{reused};
    const PrimarySubmitPlan comp_plan = StitchPrimaryStreams(single_comp);
    Expect(ValidatePrimarySubmitPlanVuid(single_comp, comp_plan),
           "stream with prologue + split main_cb satisfies VUIDs");

    unsetenv("BB_PRIMARY_WORKER_STREAMS");
    unsetenv("BB_PRIMARY_STREAM_COMPUTE");
    RefreshPrimaryStreamEnvForTest();
}

// 8. PrimaryStreamHooks, lock-free live pass-signature directory & telemetry counters
void TestHooksDirectoryAndTelemetry() {
    ClearPrimaryPassSignatureDirectory();
    SetPrimaryStreamHooks({});

    Gcn::Regs regs{};
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    regs.color_target_mask.raw = 0xFu;
    regs.color_buffers[0].base_address = 0x100000u; // non-zero guest address
    regs.color_buffers[0].pitch.tile_max = 15u;
    regs.color_buffers[0].slice.tile_max = 255u;
    regs.color_buffers[0].info.raw = (20u << 2) | (7u << 8); // bound RGBA16F format
    const float scale[2] = {1.0f, 1.0f};

    PrimaryPassSignature out_sig{};
    Expect(!ResolvePrimaryPassSignature(regs, scale, out_sig),
           "empty directory returns false for clean secondary fallback");

    const PrimaryPassSignature published = MakeColorDepthSig(42, 1920, 1080, 0, 0, 0);
    PublishLivePrimaryPassSignature(regs, scale, published);
    Expect(ResolvePrimaryPassSignature(regs, scale, out_sig),
           "live directory resolves published pass signature on worker thread");
    Expect(out_sig.CompatibleForSuspendResume(published),
           "resolved pass signature matches published signature");

    // Task 2 hook override test (LookupColorAttachmentFn)
    PrimaryStreamHooks hooks{};
    hooks.lookup_color_attachment = [](const Gcn::ColorBuffer&, const float*,
                                       PrimaryAttachmentDesc& dst, void*) noexcept -> bool {
        dst.image = FakeImage(88);
        dst.image_view = FakeView(88);
        dst.format = vk::Format::eR8G8B8A8Unorm;
        dst.layout = vk::ImageLayout::eColorAttachmentOptimal;
        dst.width = 1280;
        dst.height = 720;
        dst.num_samples = 1;
        dst.base_mip_level = 0;
        dst.layer_count = 1;
        return true;
    };
    SetPrimaryStreamHooks(hooks);
    PrimaryPassSignature hooked_sig{};
    Expect(ResolvePrimaryPassSignature(regs, scale, hooked_sig),
           "Task 2 lookup_color_attachment hook resolves PrimaryPassSignature");
    Expect(hooked_sig.colors[0].image_view == FakeView(88),
           "hooked signature carries TargetViewDirectory image_view");
    ExpectEq(hooked_sig.render_area.extent.width, 1280u, "hooked render_area width");
    ExpectEq(hooked_sig.render_area.extent.height, 720u, "hooked render_area height");
    SetPrimaryStreamHooks({});
    ClearPrimaryPassSignatureDirectory();

    // Telemetry snapshot & reset
    (void)TakePrimaryStreamStatsSnapshot(true);
    NotePrimaryStreamsSubmitted(4u, 3u, 6u, 2u, 1u);
    const PrimaryStreamStatsSnapshot snap = TakePrimaryStreamStatsSnapshot(true);
    ExpectEq(snap.submitted_streams, 4u, "telemetry submitted_streams");
    ExpectEq(snap.merged_boundaries, 3u, "telemetry merged_boundaries");
    ExpectEq(snap.fixups_elided, 6u, "telemetry fixups_elided");
    ExpectEq(snap.fixups_used, 2u, "telemetry fixups_used");
    ExpectEq(snap.compute_dispatches, 1u, "telemetry compute_dispatches");
}

} // namespace

int main() {
    InstallMockVkDispatcher();

    TestMergeFourCompatibleStreams();
    TestRenderTargetChangeBetweenS1AndS2();
    TestRadvBaseMipLevelGuard();
    TestPrologueOrderingAndHoisting();
    TestClosedPassVuidGuarantee();
    TestOptInEnvironmentDefaults();
    TestFixupsPoolAndStreamCompute();
    TestHooksDirectoryAndTelemetry();

    if (g_failures != 0) {
        std::printf("wave5-primary-worker-streams-test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("wave5-primary-worker-streams-test: ALL PASSED\n");
    return 0;
}

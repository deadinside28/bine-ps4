// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 8 Task 3 standalone unit tests for the bine-ps4 translation layer:
//   1. Opt-in BB_VK_READONLY_STORE_NONE / BB_VK_NARROW_BARRIERS / BB_VK_PRESERVE_DCC default =0.
//   2. storeOp = eNone selection across all 4 read-only / read-write depth & stencil layout
//      combinations (both direct policy and recorded Dynamic Rendering via vk::detail::DispatchLoaderDynamic).
//   3. Strict loadOp = eDontCare guard (emitted ONLY when has_defined_contents == false on a
//      writable non-resuming attachment; preserved as eLoad on subsequent passes, partial
//      invalidations, RESUMING chains, read-only aspects, and unknown/evicted views).
//   4. Narrow synchronization barriers without eAllCommands, narrowed swapchain image_acquired
//      wait stage, read-only depth attachment transit access, and read-only compute skip.
//   5. Presenter DCC preservation policy: eTransferSrcOptimal (eAllTransfer / eTransferRead) vs
//      eGeneral fallback when frame dumps or UAV mod passes are active.

#include "render/worker_command_stream.h"
#include "render/compute_dispatch_cache.h"
#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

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

template <typename T>
void ExpectEq(T got, T want, std::string_view msg) {
    if (got != want) {
        std::printf("FAIL: %.*s\n", static_cast<int>(msg.size()), msg.data());
        ++g_failures;
    }
}

vk::Image FakeImage(std::uint64_t id) noexcept {
    return vk::Image{std::bit_cast<VkImage>(0x18000000ull + id * 0x100ull)};
}

vk::ImageView FakeView(std::uint64_t id) noexcept {
    return vk::ImageView{std::bit_cast<VkImageView>(0x28000000ull + id * 0x100ull)};
}

vk::Pipeline FakePipeline(std::uint64_t id) noexcept {
    return vk::Pipeline{std::bit_cast<VkPipeline>(0x38000000ull + id * 0x100ull)};
}

vk::PipelineLayout FakePipelineLayout(std::uint64_t id) noexcept {
    return vk::PipelineLayout{std::bit_cast<VkPipelineLayout>(0x48000000ull + id * 0x100ull)};
}

struct CapturedRendering {
    VkCommandBuffer cb = nullptr;
    VkRenderingFlags flags = 0;
    u32 color_count = 0;
    VkAttachmentLoadOp color0_load = VK_ATTACHMENT_LOAD_OP_MAX_ENUM;
    VkAttachmentStoreOp color0_store = VK_ATTACHMENT_STORE_OP_MAX_ENUM;
    bool has_depth = false;
    VkImageLayout depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkAttachmentLoadOp depth_load = VK_ATTACHMENT_LOAD_OP_MAX_ENUM;
    VkAttachmentStoreOp depth_store = VK_ATTACHMENT_STORE_OP_MAX_ENUM;
    bool has_stencil = false;
    VkImageLayout stencil_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkAttachmentLoadOp stencil_load = VK_ATTACHMENT_LOAD_OP_MAX_ENUM;
    VkAttachmentStoreOp stencil_store = VK_ATTACHMENT_STORE_OP_MAX_ENUM;
};

struct CapturedBarrier {
    VkCommandBuffer cb = nullptr;
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stage = 0;
    VkAccessFlags2 dst_access = 0;
};

std::vector<CapturedRendering> g_renderings;
std::vector<CapturedBarrier> g_barriers;

VKAPI_ATTR VkResult VKAPI_CALL MockBeginCommandBuffer(VkCommandBuffer,
                                                      const VkCommandBufferBeginInfo*) {
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL MockEndCommandBuffer(VkCommandBuffer) {
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL MockCmdBeginRendering(VkCommandBuffer cb,
                                                 const VkRenderingInfo* info) {
    CapturedRendering cap{.cb = cb};
    if (info != nullptr) {
        cap.flags = info->flags;
        cap.color_count = info->colorAttachmentCount;
        if (info->colorAttachmentCount > 0 && info->pColorAttachments != nullptr) {
            cap.color0_load = info->pColorAttachments[0].loadOp;
            cap.color0_store = info->pColorAttachments[0].storeOp;
        }
        if (info->pDepthAttachment != nullptr) {
            cap.has_depth = true;
            cap.depth_layout = info->pDepthAttachment->imageLayout;
            cap.depth_load = info->pDepthAttachment->loadOp;
            cap.depth_store = info->pDepthAttachment->storeOp;
        }
        if (info->pStencilAttachment != nullptr) {
            cap.has_stencil = true;
            cap.stencil_layout = info->pStencilAttachment->imageLayout;
            cap.stencil_load = info->pStencilAttachment->loadOp;
            cap.stencil_store = info->pStencilAttachment->storeOp;
        }
    }
    g_renderings.push_back(cap);
}

VKAPI_ATTR void VKAPI_CALL MockCmdEndRendering(VkCommandBuffer) {}

VKAPI_ATTR void VKAPI_CALL MockCmdPipelineBarrier2(VkCommandBuffer cb,
                                                   const VkDependencyInfo* dep) {
    if (dep != nullptr && dep->memoryBarrierCount > 0 && dep->pMemoryBarriers != nullptr) {
        g_barriers.push_back(CapturedBarrier{
            .cb = cb,
            .src_stage = dep->pMemoryBarriers[0].srcStageMask,
            .src_access = dep->pMemoryBarriers[0].srcAccessMask,
            .dst_stage = dep->pMemoryBarriers[0].dstStageMask,
            .dst_access = dep->pMemoryBarriers[0].dstAccessMask,
        });
    }
}

VKAPI_ATTR void VKAPI_CALL MockCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) {}

VKAPI_ATTR void VKAPI_CALL MockCmdPushConstants(VkCommandBuffer, VkPipelineLayout,
                                                VkShaderStageFlags, uint32_t, uint32_t,
                                                const void*) {}

VKAPI_ATTR void VKAPI_CALL MockCmdPushDescriptorSetKHR(VkCommandBuffer, VkPipelineBindPoint,
                                                       VkPipelineLayout, uint32_t, uint32_t,
                                                       const VkWriteDescriptorSet*) {}

VKAPI_ATTR void VKAPI_CALL MockCmdDispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t) {}

VKAPI_ATTR VkResult VKAPI_CALL MockResetCommandPool(VkDevice, VkCommandPool,
                                                    VkCommandPoolResetFlags) {
    return VK_SUCCESS;
}

void InstallMockDispatcher(vk::detail::DispatchLoaderDynamic& d) noexcept {
    d.vkBeginCommandBuffer = &MockBeginCommandBuffer;
    d.vkEndCommandBuffer = &MockEndCommandBuffer;
    d.vkCmdBeginRendering = &MockCmdBeginRendering;
    d.vkCmdEndRendering = &MockCmdEndRendering;
    d.vkCmdPipelineBarrier2 = &MockCmdPipelineBarrier2;
    d.vkCmdBindPipeline = &MockCmdBindPipeline;
    d.vkCmdPushConstants = &MockCmdPushConstants;
    d.vkCmdPushDescriptorSetKHR = &MockCmdPushDescriptorSetKHR;
    d.vkCmdDispatch = &MockCmdDispatch;
    d.vkResetCommandPool = &MockResetCommandPool;
}

void ResetAllWave8Env() noexcept {
    unsetenv("BB_VK_READONLY_STORE_NONE");
    unsetenv("BB_VK_NARROW_BARRIERS");
    unsetenv("BB_VK_PRESERVE_DCC");
    unsetenv("BB_PRIMARY_STREAM_COMPUTE");
    unsetenv("BB_FINAL_DUMP_TRIGGER");
    unsetenv("BB_SEQUENCE_DUMP_TRIGGER");
    RefreshPrimaryStreamEnvForTest();
    GlobalAttachmentContentsTracker().Clear();
    g_renderings.clear();
    g_barriers.clear();
}

PrimaryPassSignature MakeDepthStencilSig(vk::ImageView color_view, vk::ImageView ds_view,
                                         vk::ImageLayout ds_layout, u32 base_mip = 0) noexcept {
    PrimaryPassSignature sig{};
    sig.color_count = 1;
    sig.colors[0] = PrimaryAttachmentDesc{
        .image = FakeImage(1),
        .image_view = color_view,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .layout = vk::ImageLayout::eColorAttachmentOptimal,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = base_mip,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    };
    sig.has_depth = true;
    sig.depth = PrimaryAttachmentDesc{
        .image = FakeImage(2),
        .image_view = ds_view,
        .format = vk::Format::eD32SfloatS8Uint,
        .layout = ds_layout,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = base_mip,
        .layer_count = 1,
        .is_depth = true,
        .has_stencil = true,
    };
    sig.render_area = vk::Rect2D{.offset = {0, 0}, .extent = {1920, 1080}};
    return sig;
}

void TestOptInDefaultsOff() {
    ResetAllWave8Env();

    Expect(!VkReadonlyStoreNoneEnabled(), "BB_VK_READONLY_STORE_NONE must default to 0");
    Expect(!VkNarrowBarriersEnabled(), "BB_VK_NARROW_BARRIERS must default to 0");
    Expect(!VkPreserveDccEnabled(), "BB_VK_PRESERVE_DCC must default to 0");

    const auto off_ops =
        SelectDepthStencilStoreOps(vk::ImageLayout::eDepthStencilReadOnlyOptimal, false);
    ExpectEq(off_ops.depth, vk::AttachmentStoreOp::eStore, "disabled depth storeOp must stay eStore");
    ExpectEq(off_ops.stencil, vk::AttachmentStoreOp::eStore,
             "disabled stencil storeOp must stay eStore");

    ExpectEq(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/false,
                                    /*has_defined_contents=*/false,
                                    /*aspect_writable_in_layout=*/true,
                                    /*readonly_store_none_enabled=*/false),
             vk::AttachmentLoadOp::eLoad, "disabled loadOp must stay eLoad even when undefined");

    ExpectEq(SelectSubmitWaitStageMask(/*is_present_submit=*/true, /*wait_index=*/0,
                                       /*wait_value=*/0, /*narrow_barriers_enabled=*/false),
             vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eAllCommands},
             "disabled Present wait stage must stay eAllCommands");

    ExpectEq(SelectDepthAttachmentTransitAccess(vk::ImageLayout::eDepthStencilReadOnlyOptimal,
                                                /*narrow_barriers_enabled=*/false),
             vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                 vk::AccessFlagBits2::eDepthStencilAttachmentRead,
             "disabled depth transit access must keep Write | Read");

    ExpectEq(SelectPresentFrameLayout(/*preserve_dcc_enabled=*/false, /*dump_or_uav_active=*/false),
             vk::ImageLayout::eGeneral, "disabled presenter layout must stay eGeneral");
}

void TestDepthStencilStoreOpAllFourCombinations() {
    ResetAllWave8Env();
    setenv("BB_VK_READONLY_STORE_NONE", "1", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(VkReadonlyStoreNoneEnabled(), "BB_VK_READONLY_STORE_NONE=1 must enable switch");

    // 1) Depth read-only + Stencil read-only (and single-aspect read-only variants)
    {
        const auto ro_both =
            SelectDepthStencilStoreOps(vk::ImageLayout::eDepthStencilReadOnlyOptimal, true);
        ExpectEq(ro_both.depth, vk::AttachmentStoreOp::eNone,
                 "eDepthStencilReadOnlyOptimal depth -> eNone");
        ExpectEq(ro_both.stencil, vk::AttachmentStoreOp::eNone,
                 "eDepthStencilReadOnlyOptimal stencil -> eNone");

        const auto ro_depth_only =
            SelectDepthStencilStoreOps(vk::ImageLayout::eDepthReadOnlyOptimal, true);
        ExpectEq(ro_depth_only.depth, vk::AttachmentStoreOp::eNone,
                 "eDepthReadOnlyOptimal depth -> eNone");
        ExpectEq(ro_depth_only.stencil, vk::AttachmentStoreOp::eNone,
                 "eDepthReadOnlyOptimal stencil -> eNone");

        const auto ro_stencil_only =
            SelectDepthStencilStoreOps(vk::ImageLayout::eStencilReadOnlyOptimal, true);
        ExpectEq(ro_stencil_only.depth, vk::AttachmentStoreOp::eNone,
                 "eStencilReadOnlyOptimal depth -> eNone");
        ExpectEq(ro_stencil_only.stencil, vk::AttachmentStoreOp::eNone,
                 "eStencilReadOnlyOptimal stencil -> eNone");
    }

    // 2) Depth read-only + Stencil read-write
    {
        const auto ro_d_rw_s = SelectDepthStencilStoreOps(
            vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal, true);
        ExpectEq(ro_d_rw_s.depth, vk::AttachmentStoreOp::eNone,
                 "eDepthReadOnlyStencilAttachmentOptimal depth -> eNone");
        ExpectEq(ro_d_rw_s.stencil, vk::AttachmentStoreOp::eStore,
                 "eDepthReadOnlyStencilAttachmentOptimal stencil -> eStore");
    }

    // 3) Depth read-write + Stencil read-only
    {
        const auto rw_d_ro_s = SelectDepthStencilStoreOps(
            vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal, true);
        ExpectEq(rw_d_ro_s.depth, vk::AttachmentStoreOp::eStore,
                 "eDepthAttachmentStencilReadOnlyOptimal depth -> eStore");
        ExpectEq(rw_d_ro_s.stencil, vk::AttachmentStoreOp::eNone,
                 "eDepthAttachmentStencilReadOnlyOptimal stencil -> eNone");
    }

    // 4) Depth read-write + Stencil read-write
    {
        const auto rw_both =
            SelectDepthStencilStoreOps(vk::ImageLayout::eDepthStencilAttachmentOptimal, true);
        ExpectEq(rw_both.depth, vk::AttachmentStoreOp::eStore,
                 "eDepthStencilAttachmentOptimal depth -> eStore");
        ExpectEq(rw_both.stencil, vk::AttachmentStoreOp::eStore,
                 "eDepthStencilAttachmentOptimal stencil -> eStore");

        const auto rw_depth =
            SelectDepthStencilStoreOps(vk::ImageLayout::eDepthAttachmentOptimal, true);
        ExpectEq(rw_depth.depth, vk::AttachmentStoreOp::eStore,
                 "eDepthAttachmentOptimal depth -> eStore");
        ExpectEq(rw_depth.stencil, vk::AttachmentStoreOp::eStore,
                 "eDepthAttachmentOptimal stencil -> eStore");
    }

    // Verify end-to-end BuiltRenderingInfo::Build recording across all 4 layout combinations
    WorkerPrimaryPool pool{vk::Device{}, 0};
    const auto always_free = [](u64) { return true; };

    struct Case {
        vk::ImageLayout layout;
        VkAttachmentStoreOp want_d;
        VkAttachmentStoreOp want_s;
    };
    constexpr std::array<Case, 4> kCases{{
        {vk::ImageLayout::eDepthStencilReadOnlyOptimal, VK_ATTACHMENT_STORE_OP_NONE,
         VK_ATTACHMENT_STORE_OP_NONE},
        {vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal, VK_ATTACHMENT_STORE_OP_NONE,
         VK_ATTACHMENT_STORE_OP_STORE},
        {vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_STORE_OP_NONE},
        {vk::ImageLayout::eDepthStencilAttachmentOptimal, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_STORE_OP_STORE},
    }};

    for (std::size_t i = 0; i < kCases.size(); ++i) {
        g_renderings.clear();
        WorkerCommandStream* s = pool.AcquireStream(always_free);
        Expect(s != nullptr, "AcquireStream succeeded");
        const PrimaryPassSignature sig =
            MakeDepthStencilSig(FakeView(10 + i), FakeView(20 + i), kCases[i].layout);
        Expect(BeginPrimaryStreamRendering(*s, sig), "BeginPrimaryStreamRendering succeeded");
        Expect(SealPrimaryStreamPassAndFixups(*s), "SealPrimaryStreamPassAndFixups succeeded");
        Expect(g_renderings.size() == 1u, "captured 1 vkCmdBeginRendering");
        if (!g_renderings.empty()) {
            ExpectEq(g_renderings[0].depth_store, kCases[i].want_d,
                     "recorded depth.storeOp matches expected layout policy");
            ExpectEq(g_renderings[0].stencil_store, kCases[i].want_s,
                     "recorded stencil.storeOp matches expected layout policy");
        }
        pool.RecycleStream(s, 1);
    }
}

void TestLoadOpDontCareStrictHasDefinedContentsGuard() {
    ResetAllWave8Env();
    setenv("BB_VK_READONLY_STORE_NONE", "1", 1);
    RefreshPrimaryStreamEnvForTest();

    // Policy matrix checks:
    // - Clear on non-resuming pass must always stay eClear even when has_defined_contents == false.
    ExpectEq(SelectAttachmentLoadOp(/*is_clear=*/true, /*is_resuming=*/false,
                                    /*has_defined_contents=*/false,
                                    /*aspect_writable_in_layout=*/true,
                                    /*readonly_store_none_enabled=*/true),
             vk::AttachmentLoadOp::eClear, "clear must take precedence over eDontCare");

    // - Resuming pass must NEVER emit eDontCare (VUID-VkRenderingInfo-flags-06130).
    ExpectEq(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/true,
                                    /*has_defined_contents=*/false,
                                    /*aspect_writable_in_layout=*/true,
                                    /*readonly_store_none_enabled=*/true),
             vk::AttachmentLoadOp::eLoad, "resuming pass must keep eLoad");

    // - Read-only layout aspect must NEVER emit eDontCare (VUID-06145).
    ExpectEq(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/false,
                                    /*has_defined_contents=*/false,
                                    /*aspect_writable_in_layout=*/false,
                                    /*readonly_store_none_enabled=*/true),
             vk::AttachmentLoadOp::eLoad, "read-only aspect must keep eLoad");

    // - has_defined_contents == true must ALWAYS keep eLoad (partial decals / UI / shadows!).
    ExpectEq(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/false,
                                    /*has_defined_contents=*/true,
                                    /*aspect_writable_in_layout=*/true,
                                    /*readonly_store_none_enabled=*/true),
             vk::AttachmentLoadOp::eLoad, "defined contents must strictly keep eLoad");

    // - Strictly ONLY when has_defined_contents == false on a writable non-resuming pass -> eDontCare.
    ExpectEq(SelectAttachmentLoadOp(/*is_clear=*/false, /*is_resuming=*/false,
                                    /*has_defined_contents=*/false,
                                    /*aspect_writable_in_layout=*/true,
                                    /*readonly_store_none_enabled=*/true),
             vk::AttachmentLoadOp::eDontCare, "undefined writable non-resuming pass -> eDontCare");

    auto& tracker = GlobalAttachmentContentsTracker();
    const vk::ImageView untracked_view = FakeView(100);
    Expect(tracker.HasViewDefinedContents(untracked_view),
           "unknown view must fail-safe to has_defined_contents == true");

    // Lifecycle test: image creation -> first pass eDontCare -> second pass (decal/UI) eLoad ->
    // partial invalidation keeps eLoad -> full invalidation restores one-shot eDontCare -> eviction eLoad.
    constexpr u64 kColorUid = 501;
    constexpr u64 kColorAddr = 0x100000000ull;
    constexpr u64 kColorSize = 0x400000ull; // 4 MiB
    constexpr u64 kDepthUid = 502;
    constexpr u64 kDepthAddr = 0x100800000ull;
    constexpr u64 kDepthSize = 0x200000ull; // 2 MiB

    const vk::ImageView color_unorm_view = FakeView(101);
    const vk::ImageView color_srgb_view = FakeView(102);
    const vk::ImageView depth_view = FakeView(103);

    tracker.RegisterImageCreated(kColorUid, kColorAddr, kColorSize);
    tracker.BindTargetView(color_unorm_view, kColorUid, kColorAddr, kColorSize);
    tracker.BindTargetView(color_srgb_view, kColorUid, kColorAddr, kColorSize);

    tracker.RegisterImageCreated(kDepthUid, kDepthAddr, kDepthSize);
    tracker.BindTargetView(depth_view, kDepthUid, kDepthAddr, kDepthSize);

    Expect(!tracker.HasViewDefinedContents(color_unorm_view),
           "freshly created color image starts with has_defined_contents == false");
    Expect(!tracker.HasViewDefinedContents(depth_view),
           "freshly created depth image starts with has_defined_contents == false");

    WorkerPrimaryPool pool{vk::Device{}, 0};
    PrimaryFixupPool fixup_pool{vk::Device{}, 0};
    const auto always_free = [](u64) { return true; };

    // Record a merged WorkerCommandStream pass: main_cb opens with RESUMING | SUSPENDING (must keep
    // eLoad and NOT consume undefined state), then StitchPrimaryStreamsWithFixupPool records
    // RecordResumeFixup (SUSPENDING only -> true pass opener -> must emit eDontCare once!).
    WorkerCommandStream* s1 = pool.AcquireStream(always_free);
    const PrimaryPassSignature sig_rw = MakeDepthStencilSig(
        color_unorm_view, depth_view, vk::ImageLayout::eDepthStencilAttachmentOptimal);
    g_renderings.clear();
    Expect(BeginPrimaryStreamRendering(*s1, sig_rw), "s1 BeginPrimaryStreamRendering");
    Expect(SealPrimaryStreamPassAndFixups(*s1), "s1 SealPrimaryStreamPassAndFixups");
    Expect(g_renderings.size() == 1u, "s1 recorded main_cb rendering");
    if (!g_renderings.empty()) {
        ExpectEq(g_renderings[0].color0_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "RESUMING worker main_cb must keep eLoad");
        ExpectEq(g_renderings[0].depth_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "RESUMING worker main_cb depth must keep eLoad");
    }
    Expect(!tracker.HasViewDefinedContents(color_unorm_view),
           "RESUMING worker main_cb must not consume has_defined_contents == false");

    g_renderings.clear();
    std::array<WorkerCommandStream*, 1> batch1{s1};
    const PrimarySubmitPlan plan1 =
        StitchPrimaryStreamsWithFixupPool(batch1, fixup_pool, always_free);
    Expect(ValidatePrimarySubmitPlanVuid(batch1, plan1), "plan1 VUID valid");
    Expect(g_renderings.size() == 2u, "plan1 recorded resume fixup + suspend fixup");
    if (g_renderings.size() == 2u) {
        // Resume fixup opens the hardware pass: eDontCare on color, depth, and stencil!
        ExpectEq(g_renderings[0].color0_load, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                 "opening resume fixup color0 -> eDontCare");
        ExpectEq(g_renderings[0].depth_load, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                 "opening resume fixup depth -> eDontCare");
        ExpectEq(g_renderings[0].stencil_load, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                 "opening resume fixup stencil -> eDontCare");
        // Closing suspend fixup resumes to end the pass: eLoad!
        ExpectEq(g_renderings[1].color0_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "closing suspend fixup color0 -> eLoad");
        ExpectEq(g_renderings[1].depth_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "closing suspend fixup depth -> eLoad");
    }

    // Subsequent decal / UI pass via the sibling SRGB view of the SAME image: MUST be eLoad!
    Expect(tracker.HasViewDefinedContents(color_srgb_view),
           "sibling SRGB view must immediately see has_defined_contents == true");
    g_renderings.clear();
    WorkerCommandStream* s2 = pool.AcquireStream(always_free);
    const PrimaryPassSignature sig_decal = MakeDepthStencilSig(
        color_srgb_view, depth_view, vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal,
        /*base_mip=*/1); // base_mip=1 -> standalone non-resuming pass!
    Expect(BeginPrimaryStreamRendering(*s2, sig_decal), "s2 BeginPrimaryStreamRendering");
    Expect(SealPrimaryStreamPassAndFixups(*s2), "s2 SealPrimaryStreamPassAndFixups");
    if (!g_renderings.empty()) {
        ExpectEq(g_renderings[0].color0_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "partial decal/UI pass over defined image must use eLoad");
        ExpectEq(g_renderings[0].depth_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "defined depth must use eLoad");
        ExpectEq(g_renderings[0].stencil_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "defined stencil must use eLoad");
        ExpectEq(g_renderings[0].depth_store, VK_ATTACHMENT_STORE_OP_NONE,
                 "read-only depth in decal pass -> storeOp eNone");
        ExpectEq(g_renderings[0].stencil_store, VK_ATTACHMENT_STORE_OP_STORE,
                 "writable stencil in decal pass -> storeOp eStore");
    }

    // Partial invalidation (only half of kColorSize): MUST NOT reset has_defined_contents!
    tracker.InvalidateFullRange(kColorAddr, kColorSize / 2u);
    Expect(tracker.HasViewDefinedContents(color_unorm_view),
           "partial range invalidation must keep has_defined_contents == true");
    tracker.InvalidateFullRange(kColorAddr + 0x1000ull, kColorSize);
    Expect(tracker.HasViewDefinedContents(color_unorm_view),
           "shifted non-covering invalidation must keep has_defined_contents == true");

    // Full range invalidation: resets has_defined_contents == false ONLY for covered image!
    tracker.InvalidateFullRange(kColorAddr, kColorSize);
    Expect(!tracker.HasViewDefinedContents(color_unorm_view),
           "exact full range invalidation must reset color has_defined_contents to false");
    Expect(tracker.HasViewDefinedContents(depth_view),
           "unrelated depth range must remain has_defined_contents == true");

    // Next standalone pass on color gets eDontCare once, while depth stays eLoad!
    g_renderings.clear();
    WorkerCommandStream* s3 = pool.AcquireStream(always_free);
    const PrimaryPassSignature sig_after_inv = MakeDepthStencilSig(
        color_unorm_view, depth_view, vk::ImageLayout::eDepthStencilAttachmentOptimal,
        /*base_mip=*/1);
    Expect(BeginPrimaryStreamRendering(*s3, sig_after_inv), "s3 BeginPrimaryStreamRendering");
    Expect(SealPrimaryStreamPassAndFixups(*s3), "s3 SealPrimaryStreamPassAndFixups");
    if (!g_renderings.empty()) {
        ExpectEq(g_renderings[0].color0_load, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                 "post-full-invalidation pass must use eDontCare once");
        ExpectEq(g_renderings[0].depth_load, VK_ATTACHMENT_LOAD_OP_LOAD,
                 "uninvalidated depth must keep eLoad");
    }
    Expect(tracker.HasViewDefinedContents(color_unorm_view),
           "color has_defined_contents must return to true after pass");

    // Eviction fail-safe:
    tracker.InvalidateFullRange(kColorAddr, kColorSize);
    Expect(!tracker.HasViewDefinedContents(color_unorm_view), "undefined before evict");
    tracker.EvictImage(kColorUid);
    Expect(tracker.HasViewDefinedContents(color_unorm_view),
           "evicted image must fail-safe to has_defined_contents == true");

    pool.RecycleStream(s1, 1);
    pool.RecycleStream(s2, 1);
    pool.RecycleStream(s3, 1);
}

void TestNarrowBarriersExactMasksNoAllCommands() {
    ResetAllWave8Env();
    setenv("BB_VK_NARROW_BARRIERS", "1", 1);
    setenv("BB_PRIMARY_STREAM_COMPUTE", "1", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(VkNarrowBarriersEnabled(), "BB_VK_NARROW_BARRIERS=1 must enable switch");

    // 1. Exact pre-pass / post-compute memory barrier masks (0 eAllCommands / eAllGraphics / eMemory*)
    const vk::MemoryBarrier2 b = MakeNarrowPrePassBarrier();
    constexpr vk::PipelineStageFlags2 kWantSrcStage =
        vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTransfer;
    constexpr vk::AccessFlags2 kWantSrcAccess =
        vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite;
    constexpr vk::PipelineStageFlags2 kWantDstStage =
        vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eVertexInput |
        vk::PipelineStageFlagBits2::eVertexShader | vk::PipelineStageFlagBits2::eFragmentShader |
        vk::PipelineStageFlagBits2::eComputeShader;
    constexpr vk::AccessFlags2 kWantDstAccess =
        vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eIndexRead |
        vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eShaderRead;

    ExpectEq(b.srcStageMask, kWantSrcStage, "narrow barrier srcStageMask exact match");
    ExpectEq(b.srcAccessMask, kWantSrcAccess, "narrow barrier srcAccessMask exact match");
    ExpectEq(b.dstStageMask, kWantDstStage, "narrow barrier dstStageMask exact match");
    ExpectEq(b.dstAccessMask, kWantDstAccess, "narrow barrier dstAccessMask exact match");
    Expect(!bool(b.srcStageMask & vk::PipelineStageFlagBits2::eAllCommands),
           "srcStageMask must not contain eAllCommands");
    Expect(!bool(b.dstStageMask & (vk::PipelineStageFlagBits2::eAllCommands |
                                   vk::PipelineStageFlagBits2::eAllGraphics)),
           "dstStageMask must not contain eAllCommands or eAllGraphics");
    Expect(!bool(b.srcAccessMask &
                 (vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite)),
           "srcAccessMask must not contain coarse eMemoryRead/Write");
    Expect(!bool(b.dstAccessMask &
                 (vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite)),
           "dstAccessMask must not contain coarse eMemoryRead/Write");

    // Verify EmitCachedComputeCommands records MakeNarrowPrePassBarrier() end-to-end
    DirectCompute::ComputeDispatchCache cache{};
    std::array<u32, 16> ud{};
    ud[0] = 0x12345678u;
    const void* const pipe_key = reinterpret_cast<const void*>(0xCAFE0001ull);
    {
        const auto lk = cache.Lock();
        const u64 rel_hash = DirectCompute::ComputeDispatchCache::HashMaskedUserData(ud, 0x1u);
        auto& entry = cache.Allocate(pipe_key, rel_hash, 0x1u);
        entry.descriptor_ud_mask = 0x1u;
        entry.buffer_binding_gen = 7;
        entry.texture_registry_gen = 3;
        entry.texture_sampler_epoch = 2;
        entry.image_state_epoch = 5;
        entry.push_size = 16;
        entry.valid = true;
    }

    WorkerPrimaryPool pool{vk::Device{}, 0};
    const auto always_free = [](u64) { return true; };
    WorkerCommandStream* cs_stream = pool.AcquireStream(always_free);
    const PrimaryComputeContext comp_ctx{
        .pipeline_key = pipe_key,
        .pipeline = FakePipeline(1),
        .layout = FakePipelineLayout(1),
        .cache = &cache,
        .buffer_binding_gen = 7,
        .texture_registry_gen = 3,
        .texture_sampler_epoch = 2,
        .image_state_epoch = 5,
        .uses_push_descriptors = true,
        .max_push_descriptors = 32,
    };
    g_barriers.clear();
    Expect(TryRecordStreamComputeDispatch(*cs_stream, comp_ctx, ud, 4, 1, 1),
           "TryRecordStreamComputeDispatch succeeded");
    Expect(SealPrimaryStreamPassAndFixups(*cs_stream), "SealPrimaryStreamPassAndFixups compute");
    Expect(g_barriers.size() == 1u, "recorded 1 post-compute barrier");
    if (!g_barriers.empty()) {
        ExpectEq(vk::PipelineStageFlags2{g_barriers[0].src_stage}, kWantSrcStage,
                 "EmitCachedComputeCommands srcStageMask narrowed");
        ExpectEq(vk::AccessFlags2{g_barriers[0].src_access}, kWantSrcAccess,
                 "EmitCachedComputeCommands srcAccessMask narrowed");
        ExpectEq(vk::PipelineStageFlags2{g_barriers[0].dst_stage}, kWantDstStage,
                 "EmitCachedComputeCommands dstStageMask narrowed");
        ExpectEq(vk::AccessFlags2{g_barriers[0].dst_access}, kWantDstAccess,
                 "EmitCachedComputeCommands dstAccessMask narrowed");
    }
    pool.RecycleStream(cs_stream, 1);

    // 2. QueueSubmit swapchain image_acquired wait stage narrowing
    constexpr vk::PipelineStageFlags2 kWantAcquireWait =
        vk::PipelineStageFlagBits2::eColorAttachmentOutput |
        vk::PipelineStageFlagBits2::eAllTransfer;
    ExpectEq(SelectSubmitWaitStageMask(/*is_present_submit=*/true, /*wait_index=*/0,
                                       /*wait_value=*/0, /*narrow_barriers_enabled=*/true),
             kWantAcquireWait, "Present wait[0] binary image_acquired narrowed");
    ExpectEq(SelectSubmitWaitStageMask(/*is_present_submit=*/true, /*wait_index=*/1,
                                       /*wait_value=*/42, /*narrow_barriers_enabled=*/true),
             vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eAllCommands},
             "Present wait[1] timeline ready_semaphore keeps eAllCommands");
    ExpectEq(SelectSubmitWaitStageMask(/*is_present_submit=*/false, /*wait_index=*/0,
                                       /*wait_value=*/0, /*narrow_barriers_enabled=*/true),
             vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eAllCommands},
             "Non-present wait[0] keeps eAllCommands");

    // 3. BindDepthAttachment read-only layout access mask (strictly Read, no Write)
    ExpectEq(SelectDepthAttachmentTransitAccess(vk::ImageLayout::eDepthStencilReadOnlyOptimal,
                                                /*narrow_barriers_enabled=*/true),
             vk::AccessFlags2{vk::AccessFlagBits2::eDepthStencilAttachmentRead},
             "eDepthStencilReadOnlyOptimal -> strictly eDepthStencilAttachmentRead");
    ExpectEq(SelectDepthAttachmentTransitAccess(vk::ImageLayout::eDepthReadOnlyOptimal,
                                                /*narrow_barriers_enabled=*/true),
             vk::AccessFlags2{vk::AccessFlagBits2::eDepthStencilAttachmentRead},
             "eDepthReadOnlyOptimal -> strictly eDepthStencilAttachmentRead");
    ExpectEq(SelectDepthAttachmentTransitAccess(vk::ImageLayout::eStencilReadOnlyOptimal,
                                                /*narrow_barriers_enabled=*/true),
             vk::AccessFlags2{vk::AccessFlagBits2::eDepthStencilAttachmentRead},
             "eStencilReadOnlyOptimal -> strictly eDepthStencilAttachmentRead");
    ExpectEq(SelectDepthAttachmentTransitAccess(
                 vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal,
                 /*narrow_barriers_enabled=*/true),
             vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                 vk::AccessFlagBits2::eDepthStencilAttachmentRead,
             "writable stencil layout keeps Write | Read");
    ExpectEq(SelectDepthAttachmentTransitAccess(vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                                /*narrow_barriers_enabled=*/true),
             vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                 vk::AccessFlagBits2::eDepthStencilAttachmentRead,
             "writable depth/stencil layout keeps Write | Read");

    // 4. Compute read-only eShaderReadOnlyOptimal global-barrier skip & stage readiness
    Expect(!ComputeImageBindingNeedsGlobalBarrier(vk::ImageLayout::eShaderReadOnlyOptimal,
                                                  /*is_storage_write=*/false,
                                                  /*narrow_barriers_enabled=*/true),
           "read-only eShaderReadOnlyOptimal must NOT force global compute barrier");
    Expect(!ComputeImageBindingNeedsGlobalBarrier(vk::ImageLayout::eDepthStencilReadOnlyOptimal,
                                                  /*is_storage_write=*/false,
                                                  /*narrow_barriers_enabled=*/true),
           "read-only depth texture must NOT force global compute barrier");
    Expect(ComputeImageBindingNeedsGlobalBarrier(vk::ImageLayout::eGeneral,
                                                 /*is_storage_write=*/true,
                                                 /*narrow_barriers_enabled=*/true),
           "storage write image must still emit global compute barrier");
    Expect(ComputeImageBindingNeedsGlobalBarrier(vk::ImageLayout::eGeneral,
                                                 /*is_storage_write=*/false,
                                                 /*narrow_barriers_enabled=*/true),
           "eGeneral sampled image keeps global compute barrier");

    Expect(IsComputeSampledReadStateReady(
               vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
               vk::AccessFlagBits2::eShaderRead,
               vk::PipelineStageFlagBits2::eFragmentShader |
                   vk::PipelineStageFlagBits2::eComputeShader,
               /*subresources_split=*/false, /*narrow_barriers_enabled=*/true),
           "compute-visible eShaderReadOnlyOptimal must not require eAllCommands");
    Expect(!IsComputeSampledReadStateReady(
               vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
               vk::AccessFlagBits2::eShaderRead, vk::PipelineStageFlagBits2::eFragmentShader,
               /*subresources_split=*/false, /*narrow_barriers_enabled=*/true),
           "fragment-only stage without eComputeShader must still transition");
}

void TestPreserveDccTransferSrcVsGeneralPolicy() {
    ResetAllWave8Env();
    constexpr vk::ImageSubresourceRange kColorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    const vk::Image frame_img = FakeImage(77);

    // Default =0 -> eGeneral
    {
        const auto bar_off = MakePresentFrameReadBarrier(frame_img, kColorRange,
                                                         VkPreserveDccEnabled(),
                                                         PresentFrameDumpOrUavActive());
        ExpectEq(bar_off.oldLayout, vk::ImageLayout::eColorAttachmentOptimal,
                 "default oldLayout == eColorAttachmentOptimal");
        ExpectEq(bar_off.newLayout, vk::ImageLayout::eGeneral,
                 "default newLayout == eGeneral when BB_VK_PRESERVE_DCC=0");
    }

    // BB_VK_PRESERVE_DCC=1 with no dump or UAV -> eTransferSrcOptimal (eAllTransfer / eTransferRead)
    setenv("BB_VK_PRESERVE_DCC", "1", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(VkPreserveDccEnabled(), "BB_VK_PRESERVE_DCC=1 must enable switch");
    Expect(!PresentFrameDumpOrUavActive(), "no dump or UAV active by default");

    {
        const vk::ImageLayout layout =
            SelectPresentFrameLayout(VkPreserveDccEnabled(), PresentFrameDumpOrUavActive());
        ExpectEq(layout, vk::ImageLayout::eTransferSrcOptimal,
                 "normal present blit uses eTransferSrcOptimal to preserve DCC");

        const auto bar_dcc = MakePresentFrameReadBarrier(frame_img, kColorRange,
                                                         VkPreserveDccEnabled(),
                                                         PresentFrameDumpOrUavActive());
        ExpectEq(bar_dcc.srcStageMask,
                 vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eColorAttachmentOutput},
                 "DCC barrier srcStageMask == eColorAttachmentOutput");
        ExpectEq(bar_dcc.srcAccessMask,
                 vk::AccessFlags2{vk::AccessFlagBits2::eColorAttachmentWrite},
                 "DCC barrier srcAccessMask == eColorAttachmentWrite");
        ExpectEq(bar_dcc.dstStageMask,
                 vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eAllTransfer},
                 "DCC barrier dstStageMask == eAllTransfer");
        ExpectEq(bar_dcc.dstAccessMask, vk::AccessFlags2{vk::AccessFlagBits2::eTransferRead},
                 "DCC barrier dstAccessMask == eTransferRead");
        ExpectEq(bar_dcc.oldLayout, vk::ImageLayout::eColorAttachmentOptimal,
                 "DCC barrier oldLayout == eColorAttachmentOptimal");
        ExpectEq(bar_dcc.newLayout, vk::ImageLayout::eTransferSrcOptimal,
                 "DCC barrier newLayout == eTransferSrcOptimal");
    }

    // Active UAV mod -> falls back to eGeneral
    Expect(PresentFrameDumpOrUavActive(/*mod_uav_access=*/true), "UAV mod forces eGeneral");
    ExpectEq(SelectPresentFrameLayout(VkPreserveDccEnabled(),
                                      PresentFrameDumpOrUavActive(/*mod_uav_access=*/true)),
             vk::ImageLayout::eGeneral, "UAV mod layout falls back to eGeneral");

    // Active BB_FINAL_DUMP_TRIGGER -> falls back to eGeneral
    setenv("BB_FINAL_DUMP_TRIGGER", "/tmp/bb_wave8_dump_trigger_nonexistent", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(PresentFrameDumpOrUavActive(), "BB_FINAL_DUMP_TRIGGER forces eGeneral");
    ExpectEq(SelectPresentFrameLayout(VkPreserveDccEnabled(), PresentFrameDumpOrUavActive()),
             vk::ImageLayout::eGeneral, "final dump trigger layout falls back to eGeneral");

    // Active BB_SEQUENCE_DUMP_TRIGGER -> falls back to eGeneral
    unsetenv("BB_FINAL_DUMP_TRIGGER");
    setenv("BB_SEQUENCE_DUMP_TRIGGER", "/tmp/bb_wave8_seq_trigger_nonexistent", 1);
    RefreshPrimaryStreamEnvForTest();
    Expect(PresentFrameDumpOrUavActive(), "BB_SEQUENCE_DUMP_TRIGGER forces eGeneral");
    const auto bar_dump = MakePresentFrameReadBarrier(frame_img, kColorRange,
                                                      VkPreserveDccEnabled(),
                                                      PresentFrameDumpOrUavActive());
    ExpectEq(bar_dump.newLayout, vk::ImageLayout::eGeneral,
             "sequence dump trigger barrier falls back to eGeneral");

    ResetAllWave8Env();
}

} // namespace

int main() {
    InstallMockDispatcher(VULKAN_HPP_DEFAULT_DISPATCHER);

    TestOptInDefaultsOff();
    TestDepthStencilStoreOpAllFourCombinations();
    TestLoadOpDontCareStrictHasDefinedContentsGuard();
    TestNarrowBarriersExactMasksNoAllCommands();
    TestPreserveDccTransferSrcVsGeneralPolicy();

    if (g_failures != 0) {
        std::printf("wave8-narrow-barriers-dcc-store-none-test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("wave8-narrow-barriers-dcc-store-none-test: ALL PASSED\n");
    return 0;
}

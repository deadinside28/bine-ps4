// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "shim/bb_env.h"
#ifndef BINE_DGPU_STANDALONE_TEST
#include "buffers/buffer_cache.h"
#include "platforms/ps4/resources/ready_value_epoch.h"
#include "render/game_vk_caches.h"
#include "render/game_vk_recorder.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/worker_command_stream.h"
#include "shim/bbport_toggles.h"
#include "textures/image.h"
#include "textures/image_view.h"
#endif
#include "layer/bblayer_gpu_memory.h"

namespace {

bool DeviceClassSwitch(const char* name, bool integrated) noexcept {
#ifndef BINE_DGPU_STANDALONE_TEST
    return VideoCore::DeviceClassEnvOn(name, integrated);
#else
    const char* v = bb_env(name);
    if (v == nullptr || v[0] == '\0') {
        return !integrated;
    }
    return !bb_env_off(name);
#endif
}

bool MockTickFreeFalse(void*, std::uint64_t) noexcept {
    return false;
}

bool MockTickFreeTrue(void*, std::uint64_t) noexcept {
    return true;
}

void TestDeviceClassEnvDefaults() {
    unsetenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS");
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == true);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == false);

    setenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", "", 1);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == true);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == false);

    setenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", "0", 1);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == false);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == false);

    setenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", "1", 1);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == true);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == true);
    unsetenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS");
}

void TestMirrorValidVersionAndSettledReadyTick() {
    BbLayer::GpuMemory mem{};
    mem.SetBlockShift(16);

    const std::uint64_t v0 = mem.ValidVersion();
    const VkBuffer fake_buf1 = reinterpret_cast<VkBuffer>(std::uintptr_t{0x1001});
    const VkBuffer fake_buf2 = reinterpret_cast<VkBuffer>(std::uintptr_t{0x2002});

    mem.AddMirror(0x200000ull, 0x40000ull, fake_buf1, 0x900000ull, nullptr, 42ull);
    const std::uint64_t v1 = mem.ValidVersion();
    assert(v1 > v0);

    auto m = mem.MirrorAt(0x200000ull);
    assert(m.has_value());
    assert(m->ready_tick == 42ull);

    mem.SetMirrorReadyTick(0x200000ull, 55ull);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 55ull);
    mem.SetMirrorReadyTick(0x200000ull, 12ull);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 55ull);

    assert(!mem.ClearSettledMirrorReadyTicks(&MockTickFreeFalse, nullptr));
    assert(mem.ValidVersion() == v1);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 55ull);

    assert(mem.ClearSettledMirrorReadyTicks(&MockTickFreeTrue, nullptr));
    const std::uint64_t v2 = mem.ValidVersion();
    assert(v2 > v1);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 0ull);

    mem.MarkValid(0x200000ull >> 16, 0x240000ull >> 16);
    const std::uint64_t v3 = mem.ValidVersion();
    mem.RemoveMirror(0x200000ull);
    const std::uint64_t v4 = mem.ValidVersion();
    assert(v4 > v3);
    mem.AddMirror(0x200000ull, 0x40000ull, fake_buf2, 0xA00000ull, nullptr, 77ull);
    const std::uint64_t v5 = mem.ValidVersion();
    assert(v5 > v4);
    mem.MarkInvalid(0x200000ull >> 16, 0x240000ull >> 16);
    mem.RemoveMirror(0x200000ull);
}

void TestResolveValidMirrorOrMissRange() {
    BbLayer::GpuMemory mem{};
    mem.SetBlockShift(16);
    const VkBuffer fake_buf1 = reinterpret_cast<VkBuffer>(std::uintptr_t{0x3003});
    const VkBuffer fake_buf2 = reinterpret_cast<VkBuffer>(std::uintptr_t{0x4004});

    BbLayer::MemorySource out{};
    std::uint64_t ver = 0;
    std::uint64_t miss_lo = 0;
    std::uint64_t miss_hi = 0;

    // Empty fast path (valid_blocks == 0): reports full-space miss [0, ~0ull).
    assert(!mem.ResolveValidMirrorOrMissRange(0x100000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0ull && miss_hi == ~std::uint64_t{0});

    mem.AddMirror(0x200000ull, 0x40000ull, fake_buf1, 0x900000ull, nullptr, 0ull);
    mem.AddMirror(0x400000ull, 0x40000ull, fake_buf2, 0xA00000ull, nullptr, 0ull);
    // Still 0 valid blocks -> lock-free empty fast path.
    assert(!mem.ResolveValidMirrorOrMissRange(0x200000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0ull && miss_hi == ~std::uint64_t{0});

    // Mark first two 64 KiB blocks of mirror 1 valid ([0x200000, 0x220000)).
    mem.MarkValid(0x200000ull >> 16, 0x220000ull >> 16);
    assert(mem.ResolveValidMirrorOrMissRange(0x201000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(out.buffer == fake_buf1 && out.base == 0x200000ull);
    assert(ver == mem.ValidVersion());

    // Invalid single 64 KiB block inside mirror 1 ([0x220000, 0x230000)).
    assert(!mem.ResolveValidMirrorOrMissRange(0x221000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0x220000ull && miss_hi == 0x230000ull);

    // Gap before mirror 1 ([0, 0x200000)).
    assert(!mem.ResolveValidMirrorOrMissRange(0x100000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0ull && miss_hi == 0x200000ull);

    // Gap between mirror 1 and mirror 2 ([0x240000, 0x400000)).
    assert(!mem.ResolveValidMirrorOrMissRange(0x250000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0x240000ull && miss_hi == 0x400000ull);

    // Gap after mirror 2 ([0x440000, ~0ull)).
    assert(!mem.ResolveValidMirrorOrMissRange(0x500000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0x440000ull && miss_hi == ~std::uint64_t{0});

    // Invalidating all blocks restores empty fast path and bumps ValidVersion.
    const std::uint64_t v_before = mem.ValidVersion();
    mem.MarkInvalid(0x200000ull >> 16, 0x220000ull >> 16);
    assert(mem.ValidVersion() > v_before);
    assert(!mem.ResolveValidMirrorOrMissRange(0x201000ull, 256ull, out, ver, miss_lo, miss_hi));
    assert(miss_lo == 0ull && miss_hi == ~std::uint64_t{0});

    mem.RemoveMirror(0x200000ull);
    mem.RemoveMirror(0x400000ull);
}

#ifndef BINE_DGPU_STANDALONE_TEST
void TestKeepOpenSecondaryAttachments() {
    using Vulkan::CanAppendPreRecordedSecondaries;
    using Vulkan::IsCompatibleUnusedColorDepthState;
    using Vulkan::RenderState;

    RenderState open{};
    open.width = 640;
    open.height = 360;
    open.num_layers = 1;
    open.num_color_attachments = 1;
    open.color_attachments[0].image_view =
        vk::ImageView{reinterpret_cast<VkImageView>(uintptr_t{1})};
    open.color_attachments[0].image_layout = vk::ImageLayout::eColorAttachmentOptimal;
    open.depth_stencil_attachment.image_view =
        vk::ImageView{reinterpret_cast<VkImageView>(uintptr_t{2})};
    open.depth_stencil_attachment.image_layout = vk::ImageLayout::eDepthAttachmentOptimal;
    open.depth_stencil_attachment.has_depth = 1;
    assert(CanAppendPreRecordedSecondaries(open, open, true));

    RenderState next = open;
    next.num_color_attachments = 0;
    next.color_attachments[0] = {};
    assert(IsCompatibleUnusedColorDepthState(open, next, false));
    assert(!CanAppendPreRecordedSecondaries(open, next, true));

    next = open;
    next.color_attachments[0].is_clear = 1;
    assert(!CanAppendPreRecordedSecondaries(open, next, true));
    next = open;
    next.depth_stencil_attachment.depth_clear = 1;
    assert(!CanAppendPreRecordedSecondaries(open, next, true));

    next = open;
    next.width = 320;
    assert(!CanAppendPreRecordedSecondaries(open, next, true));
    next = open;
    next.num_layers = 2;
    assert(!CanAppendPreRecordedSecondaries(open, next, true));
    next = open;
    next.color_attachments[0].image_layout = vk::ImageLayout::eGeneral;
    assert(!CanAppendPreRecordedSecondaries(open, next, true));
}
#endif

} // namespace

int main() {
    TestDeviceClassEnvDefaults();
    TestMirrorValidVersionAndSettledReadyTick();
    TestResolveValidMirrorOrMissRange();
    unsetenv("BB_IMAGE_DCC_RT");
    assert(bb_env_on("BB_IMAGE_DCC_RT") == 0);
    setenv("BB_IMAGE_DCC_RT", "1", 1);
    assert(bb_env_on("BB_IMAGE_DCC_RT") != 0);
    setenv("BB_IMAGE_DCC_RT", "0", 1);
    assert(bb_env_on("BB_IMAGE_DCC_RT") == 0);
    unsetenv("BB_IMAGE_DCC_RT");

#ifndef BINE_DGPU_STANDALONE_TEST
    TestKeepOpenSecondaryAttachments();
    using Vulkan::GameVkDirect::ReadOnlyDepthAttachmentLayout;
    using Layout = vk::ImageLayout;
    assert(ReadOnlyDepthAttachmentLayout(false, true) == Layout::eDepthStencilReadOnlyOptimal);
    assert(ReadOnlyDepthAttachmentLayout(true, true) == Layout::eDepthStencilReadOnlyOptimal);
    assert(ReadOnlyDepthAttachmentLayout(false, false) == Layout::eDepthReadOnlyOptimal);
    assert(ReadOnlyDepthAttachmentLayout(true, false) == Layout::eDepthStencilReadOnlyOptimal);

    (void)Vulkan::V2Ready::ShouldEmitPassHostBarrier(true);
    assert(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true));
    Vulkan::V2Ready::NoteHostWrite();
    assert(Vulkan::V2Ready::ShouldEmitPassHostBarrier(true));
    assert(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true));
    assert(!Vulkan::V2Ready::ResolveDccBarrierFixEnabled(nullptr, false));
    assert(Vulkan::V2Ready::ResolveDccBarrierFixEnabled(nullptr, true));
    assert(!Vulkan::V2Ready::ResolveDccBarrierFixEnabled("", false));
    assert(Vulkan::V2Ready::ResolveDccBarrierFixEnabled("", true));
    assert(!Vulkan::V2Ready::ResolveDccBarrierFixEnabled("auto", false));
    assert(Vulkan::V2Ready::ResolveDccBarrierFixEnabled("auto", true));
    assert(Vulkan::V2Ready::ResolveDccBarrierFixEnabled("1", false));
    assert(!Vulkan::V2Ready::ResolveDccBarrierFixEnabled("0", true));

    unsetenv("BB_V2_READY_DCC_FIX");
    assert(!Vulkan::V2Ready::DccBarrierFixEnabled());
    assert(Vulkan::V2Ready::PartialTexFixEnabled());
    assert(Vulkan::Scheduler::KeepUnusedColorPassEnabled());

    // Problem A & B regression: in-place bindless_index upgrade (partial mip -> full mip or
    // DCC backing #0 -> promoted backing #1) must bump ReadyValues::ImageWriteGen for that
    // image tag and ImageRebindGeneration without disturbing unrelated images.
    Vulkan::V2Ready::InitializeForUnitTest();
    const std::array<std::uint32_t, 8> tsharp = {
        0x12345678u, 0x00100008u, 0x00400200u, 0x9ABCDEF0u, 0u, 0u, 0u, 0u};
    const VideoCore::ImageId img5{5};
    const VideoCore::ImageId img6{6};
    const std::uint64_t g6_before = BbResources::ReadyValues::ImageWriteGen(img6.index + 1u);
    const std::uint64_t rebind0 = Vulkan::V2Ready::ImageRebindGeneration();

    constexpr u64 view = 1234;
    Vulkan::V2Ready::RegisterImage(tsharp, 0u, 17u, img5, false, false, 1001ull, false, view);
    auto r1 = Vulkan::V2Ready::PreRegisterImageSlot(tsharp, 0u);
    assert(r1.table_slot == 17u);
    assert(r1.image_tag == img5.index + 1u);
    const std::uint64_t g5_after_coarse = r1.image_gen;

    // Starting to use the same slot as an attachment must keep existing rows valid.
    Vulkan::V2Ready::RegisterImage(tsharp, 0u, 17u, img5, true, false, 1001ull, false, view);
    assert(Vulkan::V2Ready::ImageRebindGeneration() == rebind0);
    assert(BbResources::ReadyValues::ImageWriteGen(img5.index + 1u) == g5_after_coarse);

    // NoteImageModified (remaining mip upload / EnsureBackingUsage) bumps ImageWriteGen(img5).
    Vulkan::V2Ready::NoteImageModified(img5);
    const std::uint64_t g5_after_mod =
        BbResources::ReadyValues::ImageWriteGen(img5.index + 1u);
    assert(g5_after_mod > g5_after_coarse);
    assert(BbResources::ReadyValues::ImageWriteGen(img6.index + 1u) == g6_before);

    // A real slot change on the same live image/view must invalidate the baked index.
    Vulkan::V2Ready::RegisterImage(tsharp, 0u, 42u, img5, false, false, 1001ull, false, view);
    auto r2 = Vulkan::V2Ready::PreRegisterImageSlot(tsharp, 0u);
    assert(r2.table_slot == 42u);
    assert(r2.image_gen > g5_after_mod);
    assert(Vulkan::V2Ready::ImageRebindGeneration() > rebind0);
    assert(BbResources::ReadyValues::ImageWriteGen(img6.index + 1u) == g6_before);

    // Live SceneTargets::SetSize() invalidation primitives:
    const std::uint64_t epoch0 = VideoCore::ImageStateEpoch();
    const std::uint64_t rebind_before = Vulkan::V2Ready::ImageRebindGeneration();
    VideoCore::BumpImageStateEpoch();
    Vulkan::V2Ready::BumpImageRebindGeneration();
    Vulkan::GameVkDirect::InvalidateScenePassEnv();
    Vulkan::GameVkDirect::InvalidateScenePassEnv(/*reset_last_scale=*/true);
    Vulkan::GameVkDirect::ClearPrimaryPassSignatureDirectory();
    assert(VideoCore::ImageStateEpoch() > epoch0);
    assert(Vulkan::V2Ready::ImageRebindGeneration() > rebind_before);

    // BB_GAME_VK_INDIRECT_BARRIER_FIX: default 1 (on), =0 disables.
    unsetenv("BB_GAME_VK_INDIRECT_BARRIER_FIX");
    assert(!bb_env_off("BB_GAME_VK_INDIRECT_BARRIER_FIX"));
    setenv("BB_GAME_VK_INDIRECT_BARRIER_FIX", "0", 1);
    assert(bb_env_off("BB_GAME_VK_INDIRECT_BARRIER_FIX"));
    setenv("BB_GAME_VK_INDIRECT_BARRIER_FIX", "1", 1);
    assert(!bb_env_off("BB_GAME_VK_INDIRECT_BARRIER_FIX"));
    unsetenv("BB_GAME_VK_INDIRECT_BARRIER_FIX");

    // BB_V2_READY_GC_FIX: default 1 (on), =0 disables; NoteImageDeleted(id, /*idle_gc=*/true)
    // bumps ReadyValues::ImageWriteGen(id.index) and invalidates DrawResTags::StillValid()
    // surgically without bumping global V2Ready epochs, and NoteImageTagUsed updates LRU.
    unsetenv("BB_V2_READY_GC_FIX");
    assert(!bb_env_off("BB_V2_READY_GC_FIX"));
    {
        Vulkan::GameVkDirect::DrawResTags tags{};
        tags.Add(r2.image_tag, r2.image_gen);
        assert(tags.StillValid());

        const std::uint64_t g6_before_del =
            BbResources::ReadyValues::ImageWriteGen(img6.index + 1u);
        const std::uint64_t inv_ep_before = Vulkan::V2Ready::InvalidationEpoch();
        const std::uint32_t cur_ep_before = Vulkan::V2Ready::CurrentEpoch();

        Vulkan::V2Ready::NoteImageDeleted(img5, /*idle_gc=*/true);

        assert(BbResources::ReadyValues::ImageWriteGen(img5.index + 1u) > r2.image_gen);
        assert(!tags.StillValid());
        assert(BbResources::ReadyValues::ImageWriteGen(img6.index + 1u) == g6_before_del);
        assert(Vulkan::V2Ready::InvalidationEpoch() == inv_ep_before);
        assert(Vulkan::V2Ready::CurrentEpoch() == cur_ep_before);

        const std::uint32_t saved_sec =
            BbStats::coarse_second.load(std::memory_order_relaxed);
        BbStats::coarse_second.store(100u, std::memory_order_relaxed);
        Vulkan::V2Ready::NoteImageDeleted(img6, /*idle_gc=*/true);
        assert(!Vulkan::V2Ready::IsImageUsedWithinSeconds(img6, 100ull, 20ull));
        Vulkan::V2Ready::NoteImageTagUsed(img6.index + 1u);
        assert(Vulkan::V2Ready::IsImageUsedWithinSeconds(img6, 105ull, 20ull));
        assert(!Vulkan::V2Ready::IsImageUsedWithinSeconds(img6, 125ull, 20ull));
        BbStats::coarse_second.store(saved_sec, std::memory_order_relaxed);
    }
#endif
    std::printf("[PASS] dgpu-200fps-fixes-test: all coherence, ready_tick, and env checks passed\n");
    return 0;
}

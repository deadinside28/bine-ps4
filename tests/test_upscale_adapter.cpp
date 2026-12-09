// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "bbport_settings.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/worker_command_stream.h"
#include "textures/image.h"
#include "textures/texture_cache.h"
#include "upscale/vk_scene_resolution.h"
#include "upscale/vk_temporal_upscaler.h"
#include "vulkan/instance.h"

namespace {

void TestSceneTargetsNullGuards() {
    alignas(Vulkan::Instance) std::array<std::uint8_t, sizeof(Vulkan::Instance)> dummy_inst{};
    alignas(Vulkan::Scheduler) std::array<std::uint8_t, sizeof(Vulkan::Scheduler)> dummy_sched{};
    alignas(Vulkan::Runtime) std::array<std::uint8_t, sizeof(Vulkan::Runtime)> dummy_rt{};
    const auto& inst = *reinterpret_cast<const Vulkan::Instance*>(dummy_inst.data());
    auto& sched = *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched.data());
    auto& rt = *reinterpret_cast<Vulkan::Runtime*>(dummy_rt.data());

    bool lookup_called = false;
    Vulkan::SceneTargets targets(
        inst, sched, rt,
        [&](VideoCore::ImageId id, u64 uid) -> VideoCore::Image* {
            lookup_called = true;
            (void)id;
            (void)uid;
            return nullptr;
        });

    VideoCore::ImageViewInfo view_info{};
    view_info.format = vk::Format::eR8G8B8A8Unorm;

    // Must not SIGSEGV when backend_ is null or lookup returns nullptr.
    const auto att = targets.Attachment(VideoCore::ImageId{1}, view_info);
    assert(!att.image && !att.view);
    const auto rd = targets.Read(VideoCore::ImageId{1}, view_info);
    assert(!rd.image && !rd.view);
    assert(!targets.CopyProxy(VideoCore::ImageId{1}, VideoCore::ImageId{2}));
    assert(!targets.SetSize({1280, 720}));
    targets.ResolveAll();
    targets.CleanupStaleEntries();
    (void)lookup_called;
}

void TestUpscalerModeSettingsAndPresets() {
    auto& s = BbSettings::Get();
    const int saved_upscaler = s.upscaler.load();
    const int saved_preset = s.preset.load();

    // Verify mode transitions Off -> TAA -> FSR 3.1 -> FSR 4 -> Off and preset scaling.
    s.upscaler = BbSettings::UpscalerOff;
    assert(s.upscaler.load() == BbSettings::UpscalerOff);
    assert(!BbSettings::IsFsr4(s.upscaler.load()));

    s.upscaler = BbSettings::UpscalerTaa;
    assert(s.upscaler.load() == BbSettings::UpscalerTaa);

    s.upscaler = BbSettings::UpscalerFsr3;
    s.preset = 3; // Performance
    const auto perf_sz = Vulkan::SceneResolution::ForPreset(3, {1920, 1080});
    assert(perf_sz.width == 960 && perf_sz.height == 540);

    const auto qual_sz = Vulkan::SceneResolution::ForPreset(1, {1920, 1080});
    assert(qual_sz.width == 1280 && qual_sz.height == 720);

    s.upscaler = BbSettings::UpscalerFsr4;
    assert(BbSettings::IsFsr4(s.upscaler.load()));

    s.upscaler = saved_upscaler;
    s.preset = saved_preset;
}

void TestSceneTargetsWithLiveVulkanIfAvailable() {
    std::unique_ptr<Vulkan::Instance> instance;
    try {
        instance = std::make_unique<Vulkan::Instance>(0, false);
    } catch (...) {
        std::printf("test_upscale_adapter: skipping live Vulkan SceneTargets test (no GPU)\n");
        return;
    }
    if (!instance || !instance->RawAbiHandle()) {
        return;
    }

    Vulkan::Scheduler scheduler{*instance};
    // Note: Runtime requires PageManager/MemoryManager; test SceneTargets lookup + SetSize
    // with a minimal aligned Runtime reference since SetSize/Lookup do not touch Runtime.
    alignas(Vulkan::Runtime) std::array<std::uint8_t, sizeof(Vulkan::Runtime)> dummy_rt{};
    auto& rt = *reinterpret_cast<Vulkan::Runtime*>(dummy_rt.data());

    u64 last_uid_queried = 0xDEADBEEFull;
    u32 lookup_calls = 0;
    Vulkan::SceneTargets targets(
        *instance, scheduler, rt,
        [&](VideoCore::ImageId id, u64 uid) -> VideoCore::Image* {
            ++lookup_calls;
            last_uid_queried = uid;
            (void)id;
            return nullptr;
        });

    targets.SetNative({1920, 1080});
    assert(targets.Native().width == 1920 && targets.Native().height == 1080);

    const u64 gen0 = targets.Generation();
    const u64 epoch0 = VideoCore::ImageStateEpoch();
    const u64 rebind0 = Vulkan::V2Ready::ImageRebindGeneration();

    assert(targets.SetSize({960, 540}));
    assert(targets.Reduced());
    assert(targets.Generation() > gen0);
    assert(VideoCore::ImageStateEpoch() > epoch0);
    if (Vulkan::V2Ready::Available()) {
        assert(Vulkan::V2Ready::ImageRebindGeneration() > rebind0);
    }

    VideoCore::ImageViewInfo view_info{};
    view_info.format = vk::Format::eR8G8B8A8Unorm;

    // Attachment/Read/CopyProxy pass uid=0 wildcard and must return empty without SIGSEGV when
    // lookup returns nullptr.
    const auto att = targets.Attachment(VideoCore::ImageId{7}, view_info);
    assert(!att.image && !att.view);
    assert(lookup_calls >= 1 && last_uid_queried == 0);

    const auto rd = targets.Read(VideoCore::ImageId{7}, view_info);
    assert(!rd.image && !rd.view);
    assert(last_uid_queried == 0);

    assert(!targets.CopyProxy(VideoCore::ImageId{7}, VideoCore::ImageId{8}));

    // Reset back to native.
    assert(targets.SetSize({1920, 1080}));
    assert(!targets.Reduced());
}

} // namespace

int main() {
    TestSceneTargetsNullGuards();
    TestUpscalerModeSettingsAndPresets();
    TestSceneTargetsWithLiveVulkanIfAvailable();
    std::printf("test_upscale_adapter: all tests passed\n");
    return 0;
}

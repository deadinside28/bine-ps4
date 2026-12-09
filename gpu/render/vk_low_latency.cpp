// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter for `LowLatency` over `BineGpuRenderApi`.

#include "render/vk_low_latency.h"

#include <algorithm>

#include "bbport_settings.h"
#include "render/render_abi_loader.h"
#include "vulkan/instance.h"

namespace Vulkan {

LowLatency& LowLatency::Get() {
    static LowLatency instance;
    return instance;
}

void LowLatency::Initialize(const Instance& instance) {
    const int mode = std::clamp(BbSettings::EffectiveLowLatency(), 0, 2);
    BineGpuLowLatencyStatus st{};
    bine_gpu_low_latency_status_init(&st);
    (void)RenderAbi::RequireRenderApi()->low_latency_init(instance.AbiHandle(), mode, &st);
    available_ = st.available != 0u;
    backend_ = static_cast<Backend>(st.backend);
    auto& settings = BbSettings::Get();
    settings.low_latency_supported = available_;
    settings.low_latency_backend = static_cast<int>(backend_);
}

void LowLatency::SwapchainCreated(vk::SwapchainKHR created) {
    RenderAbi::RequireRenderApi()->low_latency_swapchain_created(
        reinterpret_cast<BineGpuVkSwapchainKHR>(static_cast<VkSwapchainKHR>(created)));
}

void LowLatency::SwapchainDestroying(vk::SwapchainKHR destroying) {
    RenderAbi::RequireRenderApi()->low_latency_swapchain_destroying(
        reinterpret_cast<BineGpuVkSwapchainKHR>(static_cast<VkSwapchainKHR>(destroying)));
}

void LowLatency::ApplySettings() {
    if (!available_) {
        return;
    }
    const int mode = std::clamp(BbSettings::EffectiveLowLatency(), 0, 2);
    RenderAbi::RequireRenderApi()->low_latency_apply_mode(mode);
}

void LowLatency::SetGeneratedPresents(bool on) {
    RenderAbi::RequireRenderApi()->low_latency_set_generated_presents(on ? 1 : 0);
}

void LowLatency::GameFrameStart() {
    if (!available_) {
        return;
    }
    RenderAbi::RequireRenderApi()->low_latency_game_frame_start();
}

void LowLatency::GameFrameEnd() {
    if (!available_) {
        return;
    }
    RenderAbi::RequireRenderApi()->low_latency_game_frame_end();
}

u64 LowLatency::RenderPresentId() const {
    return RenderAbi::RequireRenderApi()->low_latency_render_present_id();
}

void LowLatency::RenderSubmitStart() {
    if (!available_) {
        return;
    }
    RenderAbi::RequireRenderApi()->low_latency_render_submit_start();
}

u64 LowLatency::RenderSubmitEnd() {
    if (!available_) {
        return 0;
    }
    return RenderAbi::RequireRenderApi()->low_latency_render_submit_end();
}

void LowLatency::PresentStart(u64 id, bool generated) {
    if (!available_ || id == 0) {
        return;
    }
    RenderAbi::RequireRenderApi()->low_latency_present_start(id, generated ? 1 : 0);
}

void LowLatency::PresentEnd(u64 id, bool generated) {
    if (!available_ || id == 0) {
        return;
    }
    RenderAbi::RequireRenderApi()->low_latency_present_end(id, generated ? 1 : 0);
}

} // namespace Vulkan

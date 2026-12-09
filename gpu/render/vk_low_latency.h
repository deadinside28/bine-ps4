// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for `LowLatency`
// (`VK_NV_low_latency2` NVIDIA Reflex + `VK_AMD_anti_lag` AMD Anti-Lag 2).
#pragma once

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

class LowLatency {
public:
    static LowLatency& Get();

    enum class Backend { None = 0, Reflex = 1, AntiLag = 2 };

    void Initialize(const Instance& instance);
    [[nodiscard]] bool Available() const noexcept { return available_; }
    [[nodiscard]] Backend GetBackend() const noexcept { return backend_; }

    void SwapchainCreated(vk::SwapchainKHR swapchain);
    void SwapchainDestroying(vk::SwapchainKHR swapchain);
    void ApplySettings();
    void SetGeneratedPresents(bool on);

    void GameFrameStart();
    void GameFrameEnd();

    [[nodiscard]] u64 RenderPresentId() const;
    void RenderSubmitStart();
    u64 RenderSubmitEnd();
    void PresentStart(u64 id, bool generated);
    void PresentEnd(u64 id, bool generated);

private:
    bool available_ = false;
    Backend backend_ = Backend::None;
};

} // namespace Vulkan

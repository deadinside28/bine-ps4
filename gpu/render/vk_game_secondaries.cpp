// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_VK_GAME_SECONDARIES: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h`
// delegating TLS-free per-thread secondary command-buffer pool & capture management to `BineCore`.

#include "render/vk_game_secondaries.h"

#include <algorithm>
#include <mutex>

#include "render/pipeline_rendering_formats.h"
#include "render/render_abi_loader.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan::VkGameSecondaries {

namespace {

bool EnsureConfigured() {
    static const bool enabled = [] {
        const char* value = bb_env("BB_VK_GAME_SECONDARIES");
        const bool on = value != nullptr && value[0] == '1' &&
                        (value[1] == '\0' || value[1] == ' ');
        RenderAbi::RequireRenderApi()->game_secondaries_set_enabled(on ? 1 : 0);
        return on;
    }();
    return enabled;
}

} // namespace

bool Enabled() {
    return EnsureConfigured();
}

void NoteAbort(AbortReason bine_reason) noexcept {
    RenderAbi::RequireRenderApi()->game_secondaries_note_abort(static_cast<uint32_t>(bine_reason));
}

void NoteRefused() noexcept {
    RenderAbi::RequireRenderApi()->game_secondaries_note_refused();
}

Counters Snapshot() {
    BineGpuGameSecondariesCounters abi{};
    bine_gpu_game_secondaries_counters_init(&abi);
    (void)RenderAbi::RequireRenderApi()->game_secondaries_snapshot(&abi);
    return Counters{
        .passes = abi.passes,
        .draws = abi.draws,
        .refused = abi.refused,
        .aborted = abi.aborted,
    };
}

void Report() {
    if (!Enabled()) {
        return;
    }
    RenderAbi::RequireRenderApi()->game_secondaries_report();
}

bool Active() noexcept {
    if (!EnsureConfigured()) {
        return false;
    }
    return RenderAbi::RequireRenderApi()->game_secondaries_active() != 0;
}

bool Begin(Scheduler& scheduler, const Instance& instance,
           const PipelineRenderingFormats& formats) {
    if (!Enabled()) {
        return false;
    }
    const BineGpuRenderApi* api = RenderAbi::RequireRenderApi();
    if (api->game_secondaries_active() != 0) {
        return false;
    }

    BineGpuSecondaryPassFormats abi_fmt{};
    bine_gpu_secondary_pass_formats_init(&abi_fmt);
    abi_fmt.num_color_attachments =
        std::min<u32>(formats.num_color_attachments, BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS);
    abi_fmt.rasterization_samples = static_cast<uint32_t>(formats.rasterization_samples);
    for (u32 i = 0; i < BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS; ++i) {
        abi_fmt.color_formats[i] = static_cast<uint32_t>(formats.color_formats[i]);
        abi_fmt.color_samples[i] = static_cast<uint32_t>(formats.color_samples[i]);
    }
    abi_fmt.depth_format = static_cast<uint32_t>(formats.depth_format);
    abi_fmt.stencil_format = static_cast<uint32_t>(formats.stencil_format);
    abi_fmt.depth_samples =
        static_cast<uint32_t>(formats.sample_counts.depthStencilAttachmentSamples);
    uint32_t flags = BINE_GPU_SEC_PASS_NONE;
    if (formats.mixed_depth_samples) {
        flags |= BINE_GPU_SEC_PASS_MIXED_DEPTH_SAMPLES;
    }
    if (scheduler.MixedPasses()) {
        flags |= BINE_GPU_SEC_PASS_MIXED_PASSES;
    }
    abi_fmt.flags = flags;

    BineGpuVkCommandBuffer raw_cb = nullptr;
    if (api->game_secondaries_begin(&scheduler, instance.AbiHandle(),
                                    scheduler.GetWorkSemaphore()->AbiHandle(), &abi_fmt,
                                    &raw_cb) == 0 ||
        raw_cb == nullptr) {
        return false;
    }

    const vk::CommandBuffer cb{static_cast<VkCommandBuffer>(raw_cb)};
    if (!scheduler.BeginSecondary(cb)) {
        (void)api->game_secondaries_commit_or_discard(&scheduler, /*primary_ok=*/-1, 0u, nullptr);
        return false;
    }
    return true;
}

bool Execute(Scheduler& scheduler, const RenderState& primary_state, u32 draws) {
    const BineGpuRenderApi* api = RenderAbi::RequireRenderApi();
    if (api->game_secondaries_active() == 0) {
        return false;
    }
    const bool ok = scheduler.EndSecondary(primary_state);
    BineGpuVkCommandBuffer raw_cb = nullptr;
    if (api->game_secondaries_commit_or_discard(&scheduler, ok ? 1 : 0, draws, &raw_cb) == 0 ||
        raw_cb == nullptr) {
        return false;
    }
    scheduler.ReopenForSecondaries(vk::CommandBuffer{static_cast<VkCommandBuffer>(raw_cb)});
    return true;
}

void Abort(Scheduler& scheduler, const RenderState& primary_state) {
    const BineGpuRenderApi* api = RenderAbi::RequireRenderApi();
    if (api->game_secondaries_active() == 0) {
        return;
    }
    (void)scheduler.EndSecondary(primary_state);
    api->game_secondaries_abort(&scheduler);
}

void ReleaseScheduler(const Scheduler& scheduler) {
    RenderAbi::RequireRenderApi()->game_secondaries_release_scheduler(&scheduler);
}

} // namespace Vulkan::VkGameSecondaries

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for `SubmitSync`.

#include "render/vk_submit_sync.h"

#include <algorithm>
#include <array>
#include <mutex>

#include "render/render_abi_loader.h"
#include "shim/bb_env.h"

namespace Vulkan {

namespace {

void EnsureSubmitSyncConfigured() {
    static std::once_flag once;
    std::call_once(once, [] {
        BineGpuSubmitSyncConfig cfg{};
        bine_gpu_submit_sync_config_init(&cfg);
        cfg.check_enabled = bb_env_on("BB_SUBMIT_SYNC_CHECK") ? 1u : 0u;
        cfg.log_enabled = (cfg.check_enabled != 0u || bb_env_on("BB_SUBMIT_SYNC_LOG")) ? 1u : 0u;
        RenderAbi::RequireRenderApi()->submit_sync_configure(&cfg);
    });
}

} // namespace

bool SubmitSync::Enabled() {
    EnsureSubmitSyncConfigured();
    return RenderAbi::RequireRenderApi()->submit_sync_enabled() != 0;
}

bool SubmitSync::CheckEnabled() {
    EnsureSubmitSyncConfigured();
    return RenderAbi::RequireRenderApi()->submit_sync_check_enabled() != 0;
}

void SubmitSync::NoteTimeline(vk::Semaphore bine_semaphore) {
    EnsureSubmitSyncConfigured();
    RenderAbi::RequireRenderApi()->submit_sync_note_timeline(
        reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(bine_semaphore)));
}

void SubmitSync::NoteBindSignal(vk::Semaphore bine_semaphore) {
    EnsureSubmitSyncConfigured();
    RenderAbi::RequireRenderApi()->submit_sync_note_bind_signal(
        reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(bine_semaphore)));
}

void SubmitSync::NoteBindWait(u64 bine_waitTick, u64 bine_tick) {
    EnsureSubmitSyncConfigured();
    RenderAbi::RequireRenderApi()->submit_sync_note_bind_wait(bine_waitTick, bine_tick);
}

void SubmitSync::Record(vk::Device bine_device, vk::Queue bine_queue, SubmitKind bine_kind,
                        std::span<const vk::SemaphoreSubmitInfo> bine_waits,
                        std::span<const vk::SemaphoreSubmitInfo> bine_signals) {
    EnsureSubmitSyncConfigured();
    const BineGpuRenderApi* api = RenderAbi::RequireRenderApi();
    if (api->submit_sync_enabled() == 0) {
        return;
    }
    std::array<BineGpuSemaphoreValue, BINE_GPU_MAX_SUBMIT_SEMAPHORES> waits{};
    std::array<BineGpuSemaphoreValue, BINE_GPU_MAX_SUBMIT_SEMAPHORES> signals{};
    const uint32_t wait_count = static_cast<uint32_t>(
        std::min<std::size_t>(bine_waits.size(), BINE_GPU_MAX_SUBMIT_SEMAPHORES));
    const uint32_t sig_count = static_cast<uint32_t>(
        std::min<std::size_t>(bine_signals.size(), BINE_GPU_MAX_SUBMIT_SEMAPHORES));
    for (uint32_t i = 0; i < wait_count; ++i) {
        bine_gpu_semaphore_value_init(&waits[i]);
        waits[i].semaphore =
            reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(bine_waits[i].semaphore));
        waits[i].value = bine_waits[i].value;
        waits[i].stage_mask = static_cast<uint64_t>(bine_waits[i].stageMask);
    }
    for (uint32_t i = 0; i < sig_count; ++i) {
        bine_gpu_semaphore_value_init(&signals[i]);
        signals[i].semaphore = reinterpret_cast<BineGpuVkSemaphore>(
            static_cast<VkSemaphore>(bine_signals[i].semaphore));
        signals[i].value = bine_signals[i].value;
        signals[i].stage_mask = static_cast<uint64_t>(bine_signals[i].stageMask);
    }
    api->submit_sync_record(reinterpret_cast<BineGpuVkDevice>(static_cast<VkDevice>(bine_device)),
                            reinterpret_cast<BineGpuVkQueue>(static_cast<VkQueue>(bine_queue)),
                            static_cast<uint32_t>(bine_kind), waits.data(), wait_count,
                            signals.data(), sig_count);
}

void SubmitSync::Report(const char* bine_reason) {
    EnsureSubmitSyncConfigured();
    RenderAbi::RequireRenderApi()->submit_sync_report(bine_reason);
}

} // namespace Vulkan

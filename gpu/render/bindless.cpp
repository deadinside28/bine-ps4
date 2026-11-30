// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport renderer, bindless: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h`,
// reading `Available`, `Layout`, `Set`, `ReleaseEpoch`, and `TableResetEpoch` inline in ~0 ns.

#include "render/bindless.h"

#include <atomic>

#include "render/pipeline.h"
#include "render/render_abi_loader.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "resources/ready_value_epoch.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "vulkan/instance.h"

namespace Vulkan::Bindless {

bool Requested() {
    static const bool on = !bb_env_off("BB_V2_BINDLESS");
    return on;
}

bool ReadyTickWanted() {
    static const bool on = !bb_env_off("BB_BINDLESS_READY_TICK");
    return on;
}

namespace {

bool TickCheckWanted() {
    static const bool on = bb_env_on("BB_BINDLESS_TICK_CHECK") != 0;
    return on;
}

// The state is the core's shared memory, written there; it reaches us through a const pointer.
// Loads go through std::atomic_ref<T> over a const_cast: Apple's libc++ has no atomic_ref<const T>.
[[nodiscard]] const BineGpuBindlessSharedState* SharedState() noexcept {
    static const BineGpuBindlessSharedState* const st =
        RenderAbi::RequireRenderApi()->bindless_shared_state();
    return st;
}

void OnMemoEpochBumpTrampoline(void* /*user_data*/) noexcept {
    try {
        BbResources::ReadyValues::NoteMemoEpoch();
    } catch (...) {
    }
}

void OnBindlessStatTrampoline(void* /*user_data*/, uint32_t stat_kind, uint64_t delta) noexcept {
    switch (static_cast<BineGpuBindlessStatKind>(stat_kind)) {
    case BINE_GPU_BINDLESS_STAT_POOL_FULL:
        BbStats::v2_bindless_pool_full.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_BINDLESS_STAT_RELAYOUT:
        BbStats::v2_bindless_relayouts.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_BINDLESS_STAT_STALE_RETIRE_IMG:
        BbStats::v2_bindless_stale_retire_img.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_BINDLESS_STAT_STALE_RETIRE_SMP:
        BbStats::v2_bindless_stale_retire_smp.fetch_add(delta, std::memory_order_relaxed);
        break;
    case BINE_GPU_BINDLESS_STAT_STALE_RETIRE_LIVE:
        BbStats::v2_bindless_stale_retire_live.fetch_add(delta, std::memory_order_relaxed);
        break;
    }
}

} // namespace

bool Initialize(const Instance& instance) {
    if (!Requested()) {
        return false;
    }
    const vk::ShaderStageFlags stage_flags =
        ShaderV2::ReadyWanted()
            ? (ShaderV2::ReadyGeomTessWanted()
                   ? AllGraphicsStageBits
                   : (vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment))
            : vk::ShaderStageFlags(vk::ShaderStageFlagBits::eFragment);

    BineGpuBindlessConfig cfg{};
    bine_gpu_bindless_config_init(&cfg);
    cfg.requested = 1u;
    cfg.ready_tick_wanted = ReadyTickWanted() ? 1u : 0u;
    cfg.tick_check_wanted = TickCheckWanted() ? 1u : 0u;
    cfg.shader_stage_flags = static_cast<uint32_t>(stage_flags);
    for (u32 i = 0; i < Shader::AbiV2::BindlessImageKindCount; ++i) {
        cfg.image_capacities[i] = Shader::AbiV2::BindlessImageCapacity[i];
    }
    cfg.sampler_capacity = Shader::AbiV2::BindlessSamplerCapacity;
    cfg.on_memo_epoch_bump_fn = &OnMemoEpochBumpTrampoline;
    cfg.on_stat_fn = &OnBindlessStatTrampoline;
    cfg.user_data = nullptr;

    return RenderAbi::RequireRenderApi()->bindless_init(instance.AbiHandle(), &cfg) != 0;
}

bool Available() {
    const BineGpuBindlessSharedState* st = SharedState();
    return st != nullptr &&
           std::atomic_ref<uint32_t>(const_cast<uint32_t&>(st->available)).load(std::memory_order_acquire) != 0u;
}

vk::DescriptorSetLayout Layout() {
    const BineGpuBindlessSharedState* st = SharedState();
    return st != nullptr
               ? vk::DescriptorSetLayout{reinterpret_cast<VkDescriptorSetLayout>(st->layout)}
               : vk::DescriptorSetLayout{};
}

vk::DescriptorSet Set() {
    const BineGpuBindlessSharedState* st = SharedState();
    return st != nullptr ? vk::DescriptorSet{reinterpret_cast<VkDescriptorSet>(st->set)}
                         : vk::DescriptorSet{};
}

u32 AcquireImage(Shader::AbiV2::BindlessImageKind kind, u64 view_id, vk::ImageView view,
                 vk::ImageLayout layout, bool* created) {
    int32_t out_created = 0;
    const uint32_t idx = RenderAbi::RequireRenderApi()->bindless_acquire_image(
        static_cast<uint32_t>(kind), view_id,
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view)),
        static_cast<uint32_t>(layout), created != nullptr ? &out_created : nullptr);
    if (created != nullptr) {
        *created = (out_created != 0);
    }
    return idx;
}

u32 AcquireExternalImage(Shader::AbiV2::BindlessImageKind kind, vk::ImageView view,
                         vk::ImageLayout layout, bool* created) {
    int32_t out_created = 0;
    const uint32_t idx = RenderAbi::RequireRenderApi()->bindless_acquire_external_image(
        static_cast<uint32_t>(kind),
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view)),
        static_cast<uint32_t>(layout), created != nullptr ? &out_created : nullptr);
    if (created != nullptr) {
        *created = (out_created != 0);
    }
    return idx;
}

u32 AcquireSampler(u64 key, vk::Sampler sampler) {
    return RenderAbi::RequireRenderApi()->bindless_acquire_sampler(
        key, reinterpret_cast<BineGpuVkSampler>(static_cast<VkSampler>(sampler)));
}

void ReleaseView(u64 view_id, bool v2_ready_cleared) {
    if (!Available() || view_id == 0) {
        return;
    }
    (void)RenderAbi::RequireRenderApi()->bindless_release_view(view_id, v2_ready_cleared ? 1 : 0);
}

void ReleaseExternalView(vk::ImageView view) {
    if (!Available() || !view) {
        return;
    }
    (void)RenderAbi::RequireRenderApi()->bindless_release_external_view(
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view)));
}

void ReleaseSampler(vk::Sampler sampler) {
    if (!Available() || !sampler) {
        return;
    }
    (void)RenderAbi::RequireRenderApi()->bindless_release_sampler(
        reinterpret_cast<BineGpuVkSampler>(static_cast<VkSampler>(sampler)));
}

u64 ReleaseEpoch() noexcept {
    const BineGpuBindlessSharedState* st = SharedState();
    return st != nullptr ? std::atomic_ref<uint64_t>(const_cast<uint64_t&>(st->release_epoch))
                               .load(std::memory_order_relaxed)
                         : 1ull;
}

u64 TableResetEpoch() noexcept {
    const BineGpuBindlessSharedState* st = SharedState();
    return st != nullptr ? std::atomic_ref<uint64_t>(const_cast<uint64_t&>(st->table_reset_epoch))
                               .load(std::memory_order_relaxed)
                         : 1ull;
}

void NotifyTick(u64 tick) {
    if (!Available()) {
        return;
    }
    RenderAbi::RequireRenderApi()->bindless_notify_tick(tick);
}

void NotifyGpuTick(u64 tick) {
    if (!Available()) {
        return;
    }
    RenderAbi::RequireRenderApi()->bindless_notify_gpu_tick(tick);
}

void PollGpu(Scheduler& scheduler) {
    if (!Available()) {
        return;
    }
    const BineGpuRenderApi* api = RenderAbi::RequireRenderApi();
    const u64 submitted = scheduler.CurrentTick();
    if (TickCheckWanted()) {
        api->bindless_note_recording_tick(submitted);
    }
    if (submitted <= 1) {
        return;
    }
    const u64 target = submitted - 1;
    const BineGpuBindlessSharedState* st = SharedState();
    const u64 known = st != nullptr ? std::atomic_ref<uint64_t>(const_cast<uint64_t&>(st->gpu_tick))
                                          .load(std::memory_order_relaxed)
                                    : 0ull;
    if (known >= target || !scheduler.IsFree(known + 1)) {
        return;
    }
    u64 free = known + 1;
    u64 busy = target + 1;
    while (busy - free > 1) {
        const u64 mid = free + (busy - free) / 2;
        if (scheduler.IsFree(mid)) {
            free = mid;
        } else {
            busy = mid;
        }
    }
    api->bindless_notify_gpu_tick(free);
}

} // namespace Vulkan::Bindless

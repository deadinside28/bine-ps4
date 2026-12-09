// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: thin C++ adapter delegating GPU BDA fault bitset scanning to `BineCore` via
// `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "buffers/fault_buffer.h"

#include <limits>

#include "buffers/buffer_cache.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "render/scheduler.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

} // namespace

FaultBuffer::FaultBuffer(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler,
                         BufferCache& buffer_cache, u32 page_bits, u64 num_pages)
    : scheduler_{scheduler},
      buffer_cache_{buffer_cache},
      api_{RequireResourcesApi()},
      bits_mirror_{BineGpuBufferState{}} {
    BineGpuFaultBufferConfig cfg{};
    bine_gpu_fault_buffer_config_init(&cfg);
    cfg.page_bits = page_bits;
    cfg.max_faults = 1024u;
    cfg.num_pages = num_pages;

    BineGpuBufferState bits_st{};
    bine_gpu_buffer_state_init(&bits_st);
    const int32_t rc =
        api_->fault_buffer_create(instance.AbiHandle(), &cfg, &handle_, &bits_st);
    ASSERT_MSG(rc == 0 && handle_ != nullptr && bits_st.valid != 0u,
               "fault_buffer_create failed ({})", rc);
    bits_mirror_ = Buffer{bits_st};
}

FaultBuffer::~FaultBuffer() {
    if (api_ != nullptr && handle_ != nullptr) {
        api_->fault_buffer_destroy(handle_);
        handle_ = nullptr;
    }
}

void FaultBuffer::ProcessFaultBuffer() {
    scheduler_.EndRendering();
    const vk::CommandBuffer cmd = scheduler_.CommandBuffer();
    const Vulkan::Breadcrumbs::Scope crumb{cmd, scheduler_.CrumbStream(), "fault buffer"};

    uint32_t slot = 0u;
    uint64_t prior_tick = 0ull;
    int32_t rc = api_->fault_buffer_begin_scan(
        handle_, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)),
        scheduler_.CurrentTick(), &slot, &prior_tick);
    if (rc == static_cast<int32_t>(VK_NOT_READY) && prior_tick != 0ull) {
        scheduler_.Wait(prior_tick);
        scheduler_.PopPendingOperations();
        rc = api_->fault_buffer_begin_scan(
            handle_, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)),
            scheduler_.CurrentTick(), &slot, &prior_tick);
    }
    ASSERT_MSG(rc == 0, "fault_buffer_begin_scan failed ({})", rc);

    scheduler_.DeferOperation([this, slot] {
        api_->fault_buffer_collect_slot(
            handle_, slot,
            [](void* ctx, uint64_t addr, uint64_t bytes) {
                ASSERT_MSG(bytes <= std::numeric_limits<u32>::max(), "fault range too large");
                LOG_INFO(Render_Vulkan, "Accessed non-GPU cached memory at {:#x}", addr);
                (void)static_cast<BufferCache*>(ctx)->ObtainBuffer(static_cast<VAddr>(addr),
                                                                   static_cast<u32>(bytes), false);
            },
            &buffer_cache_);
    });
}

} // namespace VideoCore

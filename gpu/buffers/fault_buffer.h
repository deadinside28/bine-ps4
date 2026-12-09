// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for `FaultBuffer`.
#pragma once

#include <bine/gpu_resources_abi.h>

#include "buffers/buffer.h"

namespace VideoCore {

class BufferCache;

class FaultBuffer {
public:
    FaultBuffer(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                BufferCache& bine_bufferCache, u32 bine_pageBits, u64 bine_numPages);
    ~FaultBuffer();

    FaultBuffer(const FaultBuffer&) = delete;
    FaultBuffer& operator=(const FaultBuffer&) = delete;

    [[nodiscard]] Buffer* GetFaultBuffer() noexcept {
        return &bits_mirror_;
    }
    void ProcessFaultBuffer();

private:
    Vulkan::Scheduler& scheduler_;
    BufferCache& buffer_cache_;
    const BineGpuResourcesApi* api_{nullptr};
    BineGpuFaultBufferHandle handle_{nullptr};
    Buffer bits_mirror_;
};

} // namespace VideoCore

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for
// `ImageBlitter`.
#pragma once

#include <bine/gpu_resources_abi.h>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Instance;
class Scheduler;
} // namespace Vulkan

namespace VideoCore {

class ImageBlitter {
public:
    ImageBlitter(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler);
    ~ImageBlitter();

    ImageBlitter(const ImageBlitter&) = delete;
    ImageBlitter& operator=(const ImageBlitter&) = delete;

    void ColorAsMsDepth(u32 width, u32 height, u32 num_samples, vk::Format src_format,
                        vk::Format dst_format, vk::Image source, vk::Image dest);
    void CopyMsImage(u32 width, u32 height, u32 num_samples, vk::Format format, bool src_msaa,
                     vk::Image source, vk::Image dest);

private:
    void ExecuteDraw(uint32_t blit_kind, u32 num_samples, vk::Format target_format,
                     BineGpuVkImageView src_view, u32 width, u32 height);

    Vulkan::Scheduler& scheduler_;
    const BineGpuResourcesApi* api_{nullptr};
    BineGpuBlitterHandle handle_{nullptr};
};

} // namespace VideoCore

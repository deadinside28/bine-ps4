// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: PS4 GCN surface tiler/detiler adapter delegating compute pipeline caching and
// push-descriptor dispatch to `BineCore` via `bine-sdk/include/bine/gpu_resources_abi.h` while
// keeping GCN `TileMode` specialization equations and `detile_*_comp` SPIR-V in `bine-ps4`.
#pragma once

#include <span>
#include <utility>

#include <bine/gpu_resources_abi.h>

#include "buffers/buffer.h"
#include "common/types.h"
#include "gcn/tiling.h"

namespace Vulkan {
class Instance;
class Scheduler;
class Runtime;
} // namespace Vulkan

namespace VideoCore {

struct ImageInfo;
struct Image;

class Detiler {
public:
    Detiler(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
            Vulkan::Runtime& bine_runtime, StreamBuffer& bine_streamBuffer);
    ~Detiler();

    Detiler(const Detiler&) = delete;
    Detiler& operator=(const Detiler&) = delete;

    std::pair<const Buffer*, u64> TileImage(Image& bine_image,
                                            std::span<vk::BufferImageCopy> bine_bufferCopies,
                                            const Buffer* bine_outBuffer, u64 bine_outOffset,
                                            u64 bine_vramSize = 0);

    std::pair<const Buffer*, u64> DetileImage(const Buffer* bine_inBuffer, u64 bine_inOffset,
                                              const ImageInfo& bine_info, u32 bine_firstLevel = 0);

private:
    vk::DescriptorBufferInfo LevelTable(const ImageInfo& bine_info, u32 bine_numLevels,
                                        u32 bine_firstLevel = 0);
    void Dispatch(const ImageInfo& bine_info, bool bine_tiler,
                  const vk::DescriptorBufferInfo& bine_tiled,
                  const vk::DescriptorBufferInfo& bine_linear,
                  const vk::DescriptorBufferInfo& bine_levels, u32 bine_texels);

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::Runtime& runtime;
    StreamBuffer& stream_buffer;
    const BineGpuResourcesApi* api_{nullptr};
    BineGpuComputeTilerHandle handle_{nullptr};
};

} // namespace VideoCore

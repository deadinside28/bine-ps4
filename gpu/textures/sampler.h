// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine textures: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for `Sampler`,
// preserving ~0 ns inline `Handle()` reads.
#pragma once

#include <cstddef>
#include <utility>

#include <bine/gpu_resources_abi.h>

#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Instance;
}

namespace VideoCore {

class Sampler {
public:
    Sampler(Sampler&& other) noexcept;
    Sampler& operator=(Sampler&& other) noexcept;
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    Sampler(const Vulkan::Instance& vk_instance, const Gcn::Sampler& gcn_sampler,
            Gcn::BorderColorBuffer border_table, bool depth_compare, float lod_bias_offset = 0.0f);
    ~Sampler();

    [[nodiscard]] vk::Sampler Handle() const noexcept {
        return raw_handle_;
    }

    std::size_t lru_id{};

private:
    const BineGpuResourcesApi* api_{nullptr};
    BineGpuSamplerHandle abi_handle_{nullptr};
    vk::Sampler raw_handle_{};
};

} // namespace VideoCore

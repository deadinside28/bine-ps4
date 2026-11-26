// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine textures: Vulkan sampler wrapper constructed from a GCN S# descriptor.
#pragma once

#include <cstddef>

#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Instance;
}

namespace VideoCore {

class Sampler {
public:
    Sampler(Sampler&&) noexcept = default;
    Sampler& operator=(Sampler&&) noexcept = default;
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    /// Builds a sampler from `gcn_sampler`; `depth_compare` enables comparison mode, and
    /// `lod_bias_offset` shifts mip bias (used for downscaled scene rendering).
    Sampler(const Vulkan::Instance& vk_instance, const Gcn::Sampler& gcn_sampler,
            Gcn::BorderColorBuffer border_table, bool depth_compare, float lod_bias_offset = 0.0f);
    ~Sampler();

    [[nodiscard]] vk::Sampler Handle() const noexcept {
        return handle.get();
    }

    std::size_t lru_id{};

private:
    vk::UniqueSampler handle{};
};

} // namespace VideoCore

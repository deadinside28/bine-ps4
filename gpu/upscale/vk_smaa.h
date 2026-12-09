// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: SMAA 1x (third_party/smaa, MIT) for anti_aliasing=smaa without an upscaler: run on the
// game's finished LDR scene (RGBA8, gamma space) before the UI draws over it. The game's own AA
// is off then (BbSettings::SyncAntiAliasing).

#pragma once

#include "common/types.h"
#include "vulkan/vk_common.h"
#include <bine/gpu_upscale_abi.h>

namespace Vulkan {

class Instance;
class Scheduler;

class Smaa {
public:
    Smaa(const Instance& instance, Scheduler& scheduler);
    ~Smaa();

    /// Records the three passes over `color` (sampled in `color_layout` through `color_view`, a
    /// UNORM view) of `width` x `height`. The result is Output(), RGBA8 in the GENERAL layout,
    /// readable by any later command. False: nothing recorded.
    bool Record(vk::ImageView color_view, vk::ImageLayout color_layout, u32 width, u32 height);

    [[nodiscard]] vk::Image Output() const;

private:
    const Instance& instance;
    Scheduler& scheduler;
    BineSmaaHandle backend_ = nullptr;
};

} // namespace Vulkan

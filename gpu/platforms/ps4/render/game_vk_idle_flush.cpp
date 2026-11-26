// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_IDLE_FLUSH: the switch and the thresholds (render/game_vk_idle_flush.h).
#include "render/game_vk_idle_flush.h"

#include "render/game_vk_recorder.h"
#include "platform/ps4_core_api.h"

namespace Vulkan {

bool GameVkIdleFlushEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_IDLE_FLUSH");
    return enabled;
}

bool GameVkIdleFlushCounts() noexcept {
    // The direct recorder owns the spans this policy hands over; with it off the decode path is
    // the old one and its draw pipe has its own BB_IDLE_FLUSH_DRAWS.
    static const bool counts = GameVkIdleFlushEnabled() && GameVkDirect::Enabled();
    return counts;
}

GameVkIdleFlushPolicy GameVkIdleFlushConfig() noexcept {
    static const GameVkIdleFlushPolicy policy{
        GameVkIdleFlushDraws(bb_env("BB_GAME_VK_IDLE_FLUSH_DRAWS")),
        GameVkIdleFlushCap(bb_env("BB_GAME_VK_IDLE_FLUSH_CAP"), bb_cpu_deck_opt() ? 1024 : 384)};
    return policy;
}

} // namespace Vulkan

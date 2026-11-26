// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_IDLE_FLUSH: the switch and the thresholds (render/game_vk_idle_flush.h).
#include "render/game_vk_idle_flush.h"

#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"

namespace Vulkan {

bool GameVkIdleFlushEnabled() noexcept {
    static const bool flag = bb_env_on("BB_GAME_VK_IDLE_FLUSH");
    return flag;
}

bool GameVkIdleFlushCounts() noexcept {
    // The direct recorder owns the spans this policy hands over; with it off the decode path is
    // the old one and its draw pipe has its own BB_IDLE_FLUSH_DRAWS.
    const auto* gv = BinePs4::GameVk();
    return GameVkIdleFlushEnabled() && gv && gv->enabled && gv->enabled() != 0;
}

GameVkIdleFlushPolicy GameVkIdleFlushConfig() noexcept {
    static const GameVkIdleFlushPolicy policy{
        GameVkIdleFlushDraws(bb_env("BB_GAME_VK_IDLE_FLUSH_DRAWS")),
        GameVkIdleFlushCap(bb_env("BB_GAME_VK_IDLE_FLUSH_CAP"), bb_cpu_deck_opt() ? 1024 : 384)};
    return policy;
}

} // namespace Vulkan

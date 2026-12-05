// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_IDLE_FLUSH: when a long BB_GAME_VK_DIRECT decode hands the work it has accumulated
// to the GPU, mid-DCB, instead of waiting for the guest submission's end. The decision is pure
// arithmetic (tests/test_game_vk_idle_flush.cpp): the caller supplies the work recorded since the
// last submission and whether the GPU has finished the submissions before the one being recorded.
#pragma once

#include <cstdlib>

#include "platform/ps4_core_api.h"

namespace Vulkan {

/// BB_GAME_VK_IDLE_FLUSH_DRAWS (default 96; 1..4096; 0 or less: never).
inline u32 GameVkIdleFlushDraws(const char* bine_text) noexcept {
    if (bine_text == nullptr || bine_text[0] == '\0') {
        return 96;
    }
    const long long value = std::strtoll(bine_text, nullptr, 10);
    if (value <= 0) {
        return 0;
    }
    return value > 4096 ? 4096 : u32(value);
}

/// BB_GAME_VK_IDLE_FLUSH_CAP (default 384, or 1024 with BB_CPU_DECK_OPT=1; 1..16384; 0 or less:
/// no forced submission). The decode may not let one tick grow past this: a submission of 384
/// draws is ~4 ms of GPU work on a Steam Deck, so `submit -> GpuDone` and the guest's label
/// wake-up stay short even while the GPU still runs the previous tick.
inline u32 GameVkIdleFlushCap(const char* bine_text, u32 default_cap = 384) noexcept {
    if (bine_text == nullptr || bine_text[0] == '\0') {
        return default_cap;
    }
    const long long value = std::strtoll(bine_text, nullptr, 10);
    if (value <= 0) {
        return 0;
    }
    return value > 16384 ? 16384 : u32(value);
}

/// BB_CPU_DECK_OPT=1: gate `gpu_draining` (`IsFree(tick - 2)`) signal flushes so small
/// submissions coalesce until `units >= 192` or `since_flush_us >= 1000`.
inline bool ShouldCoalesceDrainFlush(u32 units, s64 since_flush_us) noexcept {
    return units < 192 && since_flush_us < 1000;
}

/// BB_DGPU_DRAIN_COALESCE=1: gate `gpu_draining` (`IsFree(tick - 2)`) signal flushes on discrete
/// GPUs while `tick - 1` is still running so micro-submissions coalesce until `units >= 256` or
/// `since_flush_us >= 500` (`IsFree(tick - 1)` still flushes immediately with zero delay).
inline bool ShouldCoalesceDgpuDrainFlush(u32 units, s64 since_flush_us) noexcept {
    return units < 256 && since_flush_us < 500;
}

struct GameVkIdleFlushPolicy {
    /// Draws recorded since the last submission between two asks to the GPU driver. Not the size
    /// of a submission: the pending run is emptied at every pass change, the decode is not.
    u32 draws = 96;
    /// Work units (a draw or GameVkIdleFlushPolicy::DispatchUnits dispatches) that force a
    /// submission even while the previous tick still runs; 0: no forced submission.
    u32 cap = 384;

    /// One compute dispatch counts as three draws toward the cap: 128..192 dispatches of a frame
    /// are as much GPU work as 384..576 draws of it.
    static constexpr u32 DispatchUnits = 3;

    /// False: BB_GAME_VK_IDLE_FLUSH_DRAWS=0, the mechanism never asks.
    [[nodiscard]] bool Active() const noexcept { return draws != 0; }

    /// `bine_units`: work recorded since the last submission. True: the interval passed, ask.
    [[nodiscard]] bool Reached(u32 bine_units) const noexcept {
        return draws != 0 && bine_units >= draws;
    }

    /// True: the tick is at the size the cap allows; submit at the next pass boundary even when
    /// the previous tick still runs.
    [[nodiscard]] bool CapReached(u32 bine_units) const noexcept {
        return draws != 0 && cap != 0 && bine_units >= cap;
    }

    /// The next unit count to ask at after a probe that did not submit. Asking is an ioctl
    /// (throttled internally too); half an interval keeps a freed GPU from waiting for a whole
    /// one, and the counter itself is never reset by a busy answer.
    [[nodiscard]] u32 RetryAt(u32 bine_units) const noexcept {
        return bine_units + (draws > 1 ? draws / 2 : 1);
    }

    /// True: hand the work over at once (the GPU has run dry).
    [[nodiscard]] bool Due(u32 bine_units, bool bine_gpu_free) const noexcept {
        return Reached(bine_units) && bine_gpu_free;
    }

    /// True: start the next tick now (the GPU is on its last submission and this one is at the
    /// cap), keeping at most two ticks in flight.
    [[nodiscard]] bool Forced(u32 bine_units, bool bine_gpu_draining) const noexcept {
        return CapReached(bine_units) && bine_gpu_draining;
    }
};

/// BB_GAME_VK_IDLE_FLUSH=1 (default off), parsed once. False: no work on the hot path.
bool GameVkIdleFlushEnabled() noexcept;
/// BB_GAME_VK_IDLE_FLUSH=1 and BB_GAME_VK_DIRECT is on: the only mode the policy serves.
bool GameVkIdleFlushCounts() noexcept;
/// The policy with BB_GAME_VK_IDLE_FLUSH_DRAWS and BB_GAME_VK_IDLE_FLUSH_CAP applied (parsed once).
GameVkIdleFlushPolicy GameVkIdleFlushConfig() noexcept;

} // namespace Vulkan

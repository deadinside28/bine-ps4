// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// render/game_vk_idle_flush.h: when a long BB_GAME_VK_DIRECT decode may hand its accumulated
// spans to an idle GPU. No GPU: the threshold, the idle condition and the env parsing.
#include <cstdio>

#include "render/game_vk_idle_flush.h"

using Vulkan::GameVkIdleFlushCap;
using Vulkan::GameVkIdleFlushDraws;
using Vulkan::GameVkIdleFlushPolicy;

namespace {

int failures = 0;

void Expect(bool bine_condition, const char* bine_what) {
    if (!bine_condition) {
        std::printf("FAIL: %s\n", bine_what);
        ++failures;
    }
}

} // namespace

int main() {
    // Unset or empty: the measured default.
    Expect(GameVkIdleFlushDraws(nullptr) == 96, "unset draws: 96");
    Expect(GameVkIdleFlushDraws("") == 96, "empty draws: 96");
    // A non-positive or unparsable value switches the check off.
    Expect(GameVkIdleFlushDraws("0") == 0, "draws 0: never");
    Expect(GameVkIdleFlushDraws("-5") == 0, "negative draws: never");
    Expect(GameVkIdleFlushDraws("not a number") == 0, "unparsable draws: never");
    // The upper clamp keeps the counter comparison in a sane range.
    Expect(GameVkIdleFlushDraws("64") == 64, "draws 64");
    Expect(GameVkIdleFlushDraws("4096") == 4096, "draws at the clamp");
    Expect(GameVkIdleFlushDraws("999999") == 4096, "draws above the clamp");
    // The threshold is inclusive and only asks the GPU when enough draws accumulated.
    {
        GameVkIdleFlushPolicy policy;
        Expect(!policy.Reached(95), "below the threshold: not reached");
        Expect(policy.Reached(96), "at the threshold: reached");
        Expect(!policy.Due(0, true), "nothing recorded: not due");
        Expect(!policy.Due(95, true), "below the threshold: not due");
        Expect(policy.Due(96, true), "at the threshold with a free GPU: due");
        Expect(!policy.Due(96, false), "at the threshold, GPU busy: not due");
        Expect(policy.Due(4096, true), "a long run with a free GPU: due");
    }
    // BB_GAME_VK_IDLE_FLUSH_DRAWS=0: the mechanism never asks, whatever accumulated.
    {
        GameVkIdleFlushPolicy policy{GameVkIdleFlushDraws("0")};
        Expect(!policy.Active(), "draws 0: not active");
        Expect(!policy.Reached(1'000'000), "draws 0: never reached");
        Expect(!policy.Due(1'000'000, true), "draws 0: never due");
        Expect(!policy.CapReached(1'000'000), "draws 0: no cap");
    }
    // The cap: the audit's 384..512 draws (a dispatch counts as three).
    Expect(GameVkIdleFlushCap(nullptr) == 384, "unset cap: 384");
    Expect(GameVkIdleFlushCap("") == 384, "empty cap: 384");
    Expect(GameVkIdleFlushCap("0") == 0, "cap 0: no forced submission");
    Expect(GameVkIdleFlushCap("-1") == 0, "negative cap: none");
    Expect(GameVkIdleFlushCap("512") == 512, "cap 512");
    Expect(GameVkIdleFlushCap("999999") == 16384, "cap above the clamp");
    {
        GameVkIdleFlushPolicy policy;
        Expect(policy.Active(), "the default policy is active");
        Expect(!policy.CapReached(383), "below the cap");
        Expect(policy.CapReached(384), "at the cap");
        // A busy answer does not drop the count, only moves the next probe half an interval on.
        Expect(policy.RetryAt(96) == 144, "retry half an interval later");
        Expect(policy.RetryAt(384) == 432, "retry above the cap");
        Expect(!policy.Forced(383, true), "below the cap: not forced");
        Expect(!policy.Forced(384, false), "at the cap but the GPU is on this tick: not forced");
        Expect(policy.Forced(384, true), "at the cap, GPU draining: forced");
        Expect(policy.DispatchUnits == 3, "a dispatch weighs three draws");
        // 128 dispatches reach the default cap; 192 are a second one.
        Expect(policy.CapReached(128 * policy.DispatchUnits), "128 dispatches reach the cap");
    }
    {
        // BB_GAME_VK_IDLE_FLUSH_CAP=0: only the idle gate flushes, never a forced tick.
        GameVkIdleFlushPolicy policy{GameVkIdleFlushDraws(nullptr), 0};
        Expect(!policy.CapReached(1'000'000), "cap 0: never reached");
        Expect(!policy.Forced(1'000'000, true), "cap 0: never forced");
        Expect(policy.Due(96, true), "cap 0: the idle gate still works");
    }
    {
        // BB_CPU_DECK_OPT=1: cap defaults to 1024 and drain flushes coalesce below 192 units & 1 ms.
        Expect(GameVkIdleFlushCap(nullptr, 1024) == 1024, "compact/deck opt default cap: 1024");
        Expect(GameVkIdleFlushCap("512", 1024) == 512, "explicit cap overrides 1024 default");
        Expect(Vulkan::ShouldCoalesceDrainFlush(0, 0), "coalesce at 0 units, 0 us");
        Expect(Vulkan::ShouldCoalesceDrainFlush(191, 999), "coalesce at 191 units, 999 us");
        Expect(!Vulkan::ShouldCoalesceDrainFlush(192, 0), "flush at 192 units");
        Expect(!Vulkan::ShouldCoalesceDrainFlush(0, 1000), "flush at 1000 us");
    }
    if (failures != 0) {
        std::printf("%d game vk idle flush checks failed\n", failures);
        return 1;
    }
    std::printf("game vk idle flush: ok\n");
    return 0;
}

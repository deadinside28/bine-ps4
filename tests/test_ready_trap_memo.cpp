// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine 3b-traps: the hook-side chunk memo (gpu/render/ready_trap_memo.h). A chunk is armed once
// per epoch; a lift bumps the chunk's counter, so an entry of another epoch must miss and arm
// again. The scan's generation marks which chunks it named, for the hook-only count.
#include "render/ready_trap_memo.h"

#include <cassert>
#include <cstdio>

int main() {
    using Vulkan::ReadyTrapMemo;
    constexpr u64 kTsc = 1000;
    constexpr u64 chunk = 0x1234;

    ReadyTrapMemo memo;
    u64 armed = 0;

    // Nothing armed yet.
    assert(!memo.Find(chunk, 7, kTsc, armed));

    // The first arm is memoized: a second lookup in the same epoch hits.
    memo.Store(chunk, 7, 500);
    assert(memo.Find(chunk, 7, kTsc, armed));
    assert(armed == 500);

    // The scan's own moment can precede the arm (`not_after`): the entry must not count as
    // "armed before the scan".
    assert(!memo.Find(chunk, 7, 499, armed));

    // A lift bumps the epoch: the older entry is stale and the hook arms the chunk again.
    assert(!memo.Find(chunk, 8, kTsc, armed));
    memo.Store(chunk, 8, 700);
    assert(memo.Find(chunk, 8, kTsc, armed));
    assert(armed == 700);
    assert(!memo.Find(chunk, 7, kTsc, armed));

    // The scan generation is independent of the arm: once named, the chunk is no longer
    // hook-only for that generation.
    assert(memo.Scanned(chunk) == 0);
    assert(memo.CountHookOnly(3) == 1);
    memo.NoteScan(chunk, 3);
    assert(memo.Scanned(chunk) == 3);
    assert(memo.CountHookOnly(3) == 0);
    assert(memo.CountHookOnly(4) == 1); // a new scan window has not named it

    // A re-arm of the same chunk in a new epoch keeps the note: it is the chunk's, not the arm's.
    memo.Store(chunk, 9, 800);
    assert(memo.Scanned(chunk) == 3);
    assert(memo.CountHookOnly(3) == 0);

    // Chunks are independent (and a later Store of another chunk must not hide this one); the
    // re-arm above replaced the chunk's own epoch 8 entry.
    constexpr u64 other = 0x5678;
    memo.Store(other, 2, 900);
    assert(!memo.Find(chunk, 8, kTsc, armed));
    assert(memo.Find(chunk, 9, kTsc, armed) && armed == 800);
    assert(memo.Find(other, 2, kTsc, armed) && armed == 900);
    assert(!memo.Find(other, 1, kTsc, armed));

    // Reset drops every entry.
    memo.Reset();
    assert(!memo.Find(chunk, 9, kTsc, armed));
    assert(!memo.Find(other, 2, kTsc, armed));
    assert(memo.Scanned(chunk) == 0);

    std::puts("ready-trap-memo: dedup, epoch and scan generation OK");
}

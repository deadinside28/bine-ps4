// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport pass pool: the draw path's shared caches (the buffer cache's block lists, its pending
// binds) while pass workers run. A worker holds the pool's owners lock for each packet; another
// thread that uses those caches at the same time (the sequencer's submission with
// BB_PASS_POOL_TASKS=signals) takes it around that use. Short: nothing under it waits for a worker,
// and a thread that already holds it (a worker submitting from inside a pass) does not take it again.
#pragma once

#include <atomic>
#include <mutex>

#include "common/types.h"

namespace Vulkan::PassPoolCaches {

/// The pool's owners lock (PassRunner, with BB_PASS_POOL_LOCK on); null without workers.
void Install(std::mutex* owners);
/// A worker took (true) or let go of (false) the owners lock on this thread.
void NoteHeld(bool held);

/// Passes opened and not stitched yet (any thread may ask). While some are, a change of where a
/// block of guest memory lives (a VRAM mirror made or dropped at a submission: QueuePromotions,
/// QueueCopyBacks) waits for a submission without them: a worker recording now could resolve
/// the block the new way for a segment the GPU runs before the copy that makes it so.
void NoteOpened();
void NoteStitched();
[[nodiscard]] bool PassesOpen();
/// A submission left its mirror moves for a later one (statistics: TakeMovesDeferred).
void NoteMovesDeferred();
u64 TakeMovesDeferred();

/// Holds the owners lock for its scope unless there is none or this thread holds it already.
class Scope {
public:
    Scope();
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    std::mutex* locked = nullptr;
};

/// Lets go of the owners lock for its scope if this thread holds it (a worker waiting for another
/// pass, PassDeps), and takes it back after.
class Released {
public:
    Released();
    ~Released();
    Released(const Released&) = delete;
    Released& operator=(const Released&) = delete;

private:
    std::mutex* released = nullptr;
};

} // namespace Vulkan::PassPoolCaches

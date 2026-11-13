// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport pass pool, step 3.0e (BB_EXP_PASS_DEPS): with several workers, passes are recorded out of
// order. A pass recorded before an earlier one it depends on finds the caches as they were before
// that pass: a render target it samples not made yet (or made from guest memory), a buffer the
// earlier pass's compute writes not marked as GPU-written. Instead of a journal and re-recording,
// a worker waits for what it depends on:
// - images: the sequencer registers each pass's render targets when it opens it; a worker looking
//   up an image over an earlier pass's target waits until that pass is recorded;
// - buffers: a pass the sequencer handed a dispatch (compute writes buffers) makes every later
//   pass wait for it before its first packet.
// A worker waits with the pool's owners lock released. Earlier passes never wait for later ones,
// and a lane runs its passes in order, so the waits cannot form a cycle.
#pragma once

#include <span>

#include "common/types.h"

namespace Vulkan::PassDeps {

struct Range {
    VAddr start;
    VAddr end;
};

bool Enabled();

/// Sequencer: pass `order` (increasing) opened with these render targets.
void Open(u64 order, std::span<const Range> targets);
/// Sequencer: pass `order` got a dispatch packet.
void WritesBuffers(u64 order);
/// Sequencer: pass `order` will get no more packets (diagnostics of a long wait).
void Closed(u64 order);
/// A worker finished recording pass `order` (sealed it).
void Done(u64 order);

/// Worker, before the first packet of pass `order`: waits for the earlier passes that write buffers.
void Enter(u64 order);
/// Worker leaving its pass.
void Leave();
/// While one lives on a thread, WaitForWriters does not wait there (the thread holds a lock an
/// earlier pass may need: the texture cache's, from an outer lookup).
class NoWait {
public:
    NoWait();
    ~NoWait();
    NoWait(const NoWait&) = delete;
    NoWait& operator=(const NoWait&) = delete;
};
/// Worker, looking up an image over [address, address + size): waits for the earlier passes whose
/// render targets overlap it. Nothing outside a pass worker's pass.
void WaitForWriters(VAddr address, u64 size);

} // namespace Vulkan::PassDeps

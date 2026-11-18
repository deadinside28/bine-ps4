// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_READY_FLAT_ROOTS - the recording CPU resolves a Ready draw's root
// SRTs and its first dense V# slots with BbLayer::GpuMemory (in place or a VRAM mirror) and hands
// the device addresses to the module as one row of a stream-ring buffer. A module then reads a
// root word or a typed element straight through PhysicalStorageBuffer; an entry the CPU could not
// resolve stays zero and that read keeps the page-table reader.
#pragma once

#include <span>

#include "common/types.h"

namespace VideoCore {
class BufferCache;
}

namespace Vulkan {

class Pipeline;

namespace V2Ready {

/// Fills and publishes this draw's ReadyFlatArgs row, returning its device address (0: the draw
/// needs no row - no root and no V# of either stage - or the device cannot push the block). Rows
/// are unique for the life of the ring section, so a later draw never rewrites bytes a queued
/// draw still reads; the row is flushed before the returns. `current_tick` is the submission the
/// draw belongs to: it extends the row slab's ring hold when the same slab serves a later submit.
[[nodiscard]] u64 RecordFlatArgs(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                                 std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                                 u64 current_tick);

} // namespace V2Ready

} // namespace Vulkan

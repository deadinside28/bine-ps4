// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: the reading-binding memo's key and value as the hot lookup reads them
// (BufferCache::BindMemoSlot). Split out so the layout invariants are testable without the cache.
#pragma once

#include "common/types.h"

namespace VideoCore {

class Buffer;

/// The lookup checks only the key: 32 bytes, so two of them share a cache line and probing
/// inFAMOUS's ~20k bindings stays in L2.
struct BindMemoKey {
    VAddr address = 0;
    u64 generation = 0;
    u32 size = 0, second = 0;
    u64 epoch = 0;
};
static_assert(sizeof(BindMemoKey) == 32);

/// Where a decided binding is. `frame`: the BbStats::frame_number the binding was resolved in;
/// a pure in-place answer stays valid for the rest of that frame (BB_BIND_MEMO_FAST), since the
/// game's memory is bound where it is and the CPU's writes there need no upload.
struct BindMemoValue {
    const Buffer* buffer = nullptr;
    u64 offset = 0;
    bool vram = false;
    u32 frame = 0;
};
static_assert(sizeof(BindMemoValue) == 24);

} // namespace VideoCore

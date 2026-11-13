// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: a counter that grows whenever a GPU write is noted anywhere the constant checks look
// (the write tick tables, the page tracker's GPU side, the regularly GPU-written ranges, the
// pending writes of queued packets). While it holds, a range those checks found not written by
// the GPU still is not (BB_STAGE_MEMO, render/stage_memo.cpp): the answers only change the other
// way as the GPU finishes.

#pragma once

#include <atomic>
#include <cstdint>

namespace BbGpuWriteEpoch {

inline std::atomic<std::uint64_t> epoch{0};

inline void Bump() noexcept {
    epoch.fetch_add(1, std::memory_order_release);
}

[[nodiscard]] inline std::uint64_t Now() noexcept {
    return epoch.load(std::memory_order_acquire);
}

} // namespace BbGpuWriteEpoch

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_EXP_SETTLED=1 — how many draws stage B could record on a short path (plan B1): a draw
// is "settled" when its full path recorded no barrier, transitioned no image, began no render
// pass the slow way and uploaded nothing; only its own resolve, descriptors and draw remain.
// Counted per draw on the recording thread; printed every 5 s with the first reason a draw was
// not settled.

#pragma once

#include <cstdint>

namespace SettledCensus {

bool Enabled();
/// The recording thread's events during the current draw.
void OnFlush();      ///< Runtime::FlushBarriers recorded a barrier
void OnTransit();    ///< Runtime::Transit produced an image barrier
void OnFullBegin();  ///< the render targets were resolved the slow way (BeginRenderingFull)

/// One DrawRecord: the events between construction and destruction decide the draw.
class Draw {
public:
    Draw();
    ~Draw();
    Draw(const Draw&) = delete;
    Draw& operator=(const Draw&) = delete;

private:
    std::uint64_t image_bytes = 0, buffer_bytes = 0;
};

} // namespace SettledCensus

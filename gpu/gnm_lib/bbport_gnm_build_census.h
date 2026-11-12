// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_GNM_BUILD_CENSUS=1 — what the game's thread has written when it calls a libGnm draw
// (sceGnmDrawIndex*, the driver imports): can a draw's pipeline be chosen there, while the frame
// is being built (task T3.1)? Per contiguous run of command buffer, the packets since the
// previous draw are walked: how long runs are, whether they start from CLEAR_STATE, and whether
// the registers a pipeline choice needs (the VS and PS programs, colour target 0, the depth
// buffer) were set inside the run before the draw. Read-only; printed every 5 s.

#pragma once

#include <cstdint>

namespace BbGnmBuildCensus {

bool Enabled();
/// The game's thread is about to write a draw packet at `cmdbuf`.
void ObserveDraw(const std::uint32_t* cmdbuf);

} // namespace BbGnmBuildCensus

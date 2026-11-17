// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_GNM_READY_CAPTURE_PASS=shadow, the second half of stage 2a. The fold of the libGnm
// records (gpu/shim/gnm_state.cpp) publishes every draw and every ordered stream event it sees;
// stage B, as it replays the same draws, publishes what it really cut: the pass signature, the
// pass start, the selected pipeline. This module joins both sides by the draw packet's guest
// address and submission stamp and reports the differences and their causes. It changes nothing
// in the draw path.
#pragma once

#include <cstdint>

#include "common/types.h"

namespace Gcn {
union Regs;
}

namespace Vulkan {

class Pipeline;

namespace ReadyPassShadow {

/// BB_GNM_READY_CAPTURE_PASS=shadow (read once; also turns the libGnm capture on).
[[nodiscard]] bool Enabled();

/// Registers the fold's sinks. Called once from the Rasterizer constructor when Enabled().
void Register();

/// Stage B, in packet order: a draw, an ordered task, a dispatch (as PassPool's Note* calls).
void NoteStageBDraw(const Pipeline* pipeline, std::uint64_t packet, std::uint64_t stamp,
                    const Gcn::Regs& regs, bool special);
void NoteStageBTask(const void* task, bool boundary);
void NoteStageBDispatch();

/// Prints and resets the window's counters (from the stage B thread; every N draws).
void Report();

} // namespace ReadyPassShadow
} // namespace Vulkan

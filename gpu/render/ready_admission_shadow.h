// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_V2_READY_ADMIT_RECORD=shadow (step 3a-2) — the record's admission verdict, computed
// on the fold thread from the recorded draw, the published Ready variants and the same value
// tables the PM4 scan uses, is joined with the scan's own decision (PublishedDrawDecision) at
// stage B and classified: agree / false-admit / false-refuse / unscored. Writes no commands and
// changes no pipeline selection. Also answers the plan's §2.3 question: of the stage B draws whose
// final pipeline carries `gnm_unadmitted`, how many would the record have admitted.
#pragma once

#include <cstdint>

namespace BbGnmShadow {
struct PassDraw;
} // namespace BbGnmShadow

namespace Vulkan::ReadyAdmissionShadow {

/// BB_V2_READY_ADMIT_RECORD == "shadow", read once.
bool Enabled();

/// Fold thread, from the pass sink: computes the record's verdict for this draw and keeps it for
/// the stage B join. No-op when the flag is off.
void NoteRecorded(const BbGnmShadow::PassDraw& draw);

/// Stage B thread, at every graphics draw: reads the scan's decision for (packet, stamp), joins
/// it with the recorded verdict and classifies the pair. `ready_refusal` is the final pipeline's
/// ShaderV2::ReadyRefusal.
void NoteStageBDraw(std::uint64_t packet, std::uint64_t stamp, std::uint32_t ready_refusal);

/// Prints and resets one window (called from the pass shadow's periodic Report).
void Report();

} // namespace Vulkan::ReadyAdmissionShadow

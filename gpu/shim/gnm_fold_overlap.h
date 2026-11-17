// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_V2_READY_STITCH_OVERLAP's command-processor entry. The command processor used to
// wait for the whole submission's fold before decoding it (WaitSubmission); the overlap path
// retires the records of earlier submissions but decodes now, and stage A waits for each draw's
// admission decision instead (gnm_lib/bbport_gnm_ready_overlap.h).
#pragma once

#include <cstdint>

namespace BbGnmShadow {

/// Retires records of earlier stamps (what WaitSubmission did before its wait) and answers
/// whether the asynchronous fold still owes this submission. False: the fold is done (or never
/// had this submission), so every per-draw wait can be skipped.
[[nodiscard]] bool BeginSubmissionOverlap(std::uint64_t stamp);

} // namespace BbGnmShadow

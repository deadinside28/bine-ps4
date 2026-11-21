// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_STREAM_SUBMIT: the gate that decides when a long guest submission's decode hands the work
// it has recorded so far to an idle GPU (Rasterizer::StreamSubmitAtBoundary). Pure arithmetic:
// no clock, no Vulkan, so tests/test_stream_submit.cpp checks the threshold and the rate limit.
#pragma once

#include "common/types.h"

namespace Vulkan {

struct StreamSubmitGate {
    /// BB_STREAM_SUBMIT_US (default 300): decoding without a submission for this long is what
    /// makes the GPU a candidate for a mid-decode submission.
    s64 threshold_ns = 300'000;
    /// The next time the caller may ask the GPU whether it is idle (steady_clock ns). Asking is
    /// a driver call: the threshold paces it, whatever the packet rate of the decode.
    s64 next_check_ns = 0;

    /// `dirty`: GPU work was recorded since the last submission; `last_submit_ns`: when that
    /// submission went out. True: a check is due (and the next one is a threshold away).
    bool CheckDue(s64 now_ns, s64 last_submit_ns, bool dirty) noexcept {
        if (!dirty || now_ns - last_submit_ns < threshold_ns || now_ns < next_check_ns) {
            return false;
        }
        next_check_ns = now_ns + threshold_ns;
        return true;
    }
};

} // namespace Vulkan

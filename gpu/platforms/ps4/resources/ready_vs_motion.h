// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the vertex-buffer half of the object-motion decision (PipelineCache::TryReadySelection),
// taken at admission time. The same animated vertex program draws shadow/depth passes and the
// G-buffer, so the admission slot names both its motion and its plain variant; the registers say
// whether the draw may carry motion (MotionPossible), this says whether the vertex stage's own
// V#s (a stride-16 skeleton buffer) make it want motion. No Shader::Info, no pipeline.
#pragma once

#include <cstdint>

namespace BbResources {

/// Unknown: the admission could not read the V#s (or never looked). No/Yes: the same answer
/// TryReadySelection's descriptor walk gives for the draw.
enum class VsMotionBuf : std::uint8_t { Unknown = 0, No = 1, Yes = 2 };

/// The draw's answer over every admitted vertex variant: any Yes wins; otherwise one unreadable
/// or unknown variant leaves the draw Unknown; No only when every variant was read.
struct VsMotionAcc {
    bool seen = false;
    bool yes = false;
    bool unknown = false;

    void Note(VsMotionBuf variant) {
        seen = true;
        yes |= variant == VsMotionBuf::Yes;
        unknown |= variant == VsMotionBuf::Unknown;
    }
    [[nodiscard]] VsMotionBuf Result() const {
        if (!seen) {
            return VsMotionBuf::Unknown;
        }
        return yes ? VsMotionBuf::Yes : unknown ? VsMotionBuf::Unknown : VsMotionBuf::No;
    }
};

} // namespace BbResources

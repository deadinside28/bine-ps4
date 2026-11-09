// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine-dev-sdk: the draw semantics registry behind include/bine/dev_inspector.h. A graphics
// pipeline reports the plans its v2 modules carry when it is created (once per pipeline, never
// per draw); BineQueryDrawSemantics() and the frame debugger's badges read them back.
#pragma once

#include <string>

#include "bine/dev_inspector.h"
#include "common/types.h"

namespace GcnV2::Plan {
struct MotionPlan;
struct UpscaleHints;
} // namespace GcnV2::Plan

namespace BineDev {

/// What one pipeline's v2 vertex and fragment modules say. A null `vs_hints` means the vertex
/// stage is not on the v2 path: nothing is recorded then.
struct PipelinePlans {
    u64 vs_hash = 0;
    u64 ps_hash = 0;
    const GcnV2::Plan::MotionPlan* vs_motion = nullptr;
    const GcnV2::Plan::UpscaleHints* vs_hints = nullptr;
    const GcnV2::Plan::UpscaleHints* ps_hints = nullptr;
    u32 num_descriptors = 0;
};

/// The pure part: plans to the public struct.
[[nodiscard]] BineDrawSemanticInfo MakeInfo(const PipelinePlans& plans);

void NotePipeline(const PipelinePlans& plans);
void Reset();

/// "[Scene3D] [Camera: VP4x4] [Skinned] ..."; empty for an all-default info.
[[nodiscard]] std::string Badges(const BineDrawSemanticInfo& info);

} // namespace BineDev

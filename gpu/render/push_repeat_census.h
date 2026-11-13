// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_EXP_PUSH_REPEAT=1 (diagnostics) — how many of a draw's pushed descriptors equal what the
// same binding of the same layout held at the previous push (a push descriptor set keeps the
// bindings a later push leaves out while the layout stays compatible); printed every 5 s. Kept out
// of Pipeline::BindResources: its body there cost the recording thread ~3 % (Bloodborne, PC, LTO).

#pragma once

#include <span>

#include "vulkan/vk_common.h"

namespace PushRepeatCensus {

bool Enabled();
/// One push of `writes` with `layout`.
void Note(vk::PipelineLayout layout, std::span<const vk::WriteDescriptorSet> writes);

} // namespace PushRepeatCensus

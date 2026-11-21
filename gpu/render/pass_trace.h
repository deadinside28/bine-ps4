// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_PASS_TRACE: fills the render pass description the breadcrumbs keep for a GPU hang. The GPU
// stops at the pass begin (a ring timeout, no VM fault), so the report should name the
// attachments and whether the image behind a view was freed or its handle reused while the
// recorded commands still named it. Off without BB_PASS_TRACE.
#pragma once

#include "render/vk_breadcrumbs.h"

namespace Vulkan {

struct RenderState;

namespace GameVkPassTrace {

[[nodiscard]] bool Enabled() noexcept;
/// Advances the registry's pass counter and snapshots the attachments of `state`.
void Describe(const RenderState& bine_state, bool bine_resume, bool bine_mixed,
              bool bine_secondaryContents, Breadcrumbs::PassTrace& bine_out) noexcept;

} // namespace GameVkPassTrace
} // namespace Vulkan

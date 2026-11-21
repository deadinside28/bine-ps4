// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_PASS_TRACE: which guest image a Vulkan image view belonged to, for the GPU-hang report.
// A recorded render pass names its attachments only by VkImageView; when the GPU hangs at the
// pass begin (the case this port sees) the question is whether the image behind a view was freed
// or its handle reused while the recorded commands still named it. Registration is a scalar
// snapshot taken when the view is created (no Vulkan calls, no guest memory reads); destroyed
// views leave a tombstone that says when they were freed. Off without BB_PASS_TRACE.
#pragma once

#include "common/types.h"

namespace VideoCore::TextureViewTrace {

struct ViewInfo {
    u64 view = 0; ///< VkImageView as an integer
    u64 image_uid = 0;
    u64 address = 0; ///< guest address of the image
    u64 htile = 0;
    u64 cmask = 0;
    u64 fmask = 0;
    u32 guest_size = 0;
    u32 format = 0; ///< vk::Format
    u32 width = 0;
    u32 height = 0;
    u32 depth = 0;
    u32 usage = 0; ///< VkImageUsageFlags of the image
    u32 samples = 1;
    u32 created_pass = 0; ///< the pass counter at creation
};

struct Lookup {
    ViewInfo info;
    bool known = false; ///< the view was created with BB_PASS_TRACE on
    bool freed = false; ///< it was destroyed (its commands may still name the handle)
    bool reused = false; ///< the handle was destroyed and created again
    u32 age = 0; ///< passes since the view was created
    u32 freed_age = 0; ///< passes since it was destroyed
    u32 previous_freed_age = 0; ///< when reused: passes between that destroy and the new create
};

[[nodiscard]] bool Enabled() noexcept;
/// The registry's pass counter; the scheduler advances it once per noted render pass.
[[nodiscard]] u32 CurrentPass() noexcept;
void NextPass() noexcept;

void RegisterView(const ViewInfo& bine_info) noexcept;
void UnregisterView(u64 bine_view) noexcept;
[[nodiscard]] Lookup LookupView(u64 bine_view) noexcept;

} // namespace VideoCore::TextureViewTrace

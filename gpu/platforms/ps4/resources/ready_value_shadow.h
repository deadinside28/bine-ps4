// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the shadow comparison of the Ready by-value registry against the command processor's
// existing scan. Everything here is behind BB_READY_VALUE_REGISTRY=shadow; with the flag off the
// scan pays only cached-bool checks per T#/S# and no table work.
#pragma once

#include <array>

#include "platform/ps4_core_api.h"
#include "resources/ready_value_epoch.h"

namespace BbResources::ReadyValues {

/// The scan's direct MatchReadyImageSlot/MatchReadySamplerSlot answer, compared with the
/// registry's cached derivation. `direct_ok` is false when the direct match refused the sharp.
void ShadowImageDerived(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                        bool direct_ok, u32 spec_key, u8 bindless_kind, bool is_null) noexcept;
void ShadowImageMemo(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                     const MemoFill& fill) noexcept;

void ShadowSamplerDerived(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                          bool direct_ok, u32 spec_key, bool is_null,
                          bool apply_scene_mip_bias = false) noexcept;
void ShadowSamplerMemo(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                       const MemoFill& fill, bool apply_scene_mip_bias = false) noexcept;

/// Prints the window's counters when it ends (BB_SECTIONS-style time window).
void ReportShadow() noexcept;

} // namespace BbResources::ReadyValues

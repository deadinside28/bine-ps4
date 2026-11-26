// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: one vertex variant's answer for BbResources::VsMotionBuf. Header-only because the
// scan and the record admission each guard the table read with their own fault recovery.
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <span>

#include "bine/frontend.h"
#include "gcn/sharps.h"
#include "platform/ps4_host_bridge.h"
#include "resources/ready_vs_motion.h"

namespace BbResources {

/// The rule of PipelineCache::TryReadySelection (pipeline_select_ready.cpp): a storage-buffer V#
/// of the vertex stage with stride 16 and a skeleton-sized range names a motion draw.
/// `guarded(body)` runs body under the caller's fault recovery and returns false on a fault.
/// `valid_ud` names the user-data words the record really has: a descriptor sourced from a word
/// it does not have is unknown, never "no".
template <typename Guard>
[[nodiscard]] VsMotionBuf ClassifyVertexSharps(
    std::span<const BineReadyDescriptorBinding> sharps, std::span<const std::uint32_t> ud,
    std::uint16_t valid_ud, Guard&& guarded) {
    bool unknown = false;
    for (const auto& desc : sharps) {
        if (desc.kind != 0u /* DescriptorKind::StorageBuffer */) {
            continue;
        }
        std::uint32_t need = 0;
        for (std::uint32_t i = 0; i < desc.dwords && i < 8; ++i) {
            const std::uint32_t src = desc.source[i];
            if (src >= 16) {
                continue; // an immediate dword: nothing to be valid
            }
            need |= 1u << src;
            if ((((desc.table_mask | desc.nested_mask) >> i) & 1u) != 0 && src + 1 < 16) {
                need |= 1u << (src + 1);
            }
        }
        if ((valid_ud & need) != need) {
            unknown = true;
            continue;
        }
        std::array<std::uint32_t, 8> words{};
        bool resolved = false;
        if (!guarded([&] {
                resolved = BinePs4::Ready()->resolve_bind_table_binding(
                               &desc, ud.data(), static_cast<std::uint32_t>(ud.size()),
                               words.data()) != 0;
            }) ||
            !resolved) {
            unknown = true;
            continue;
        }
        ::Gcn::Buffer sharp{};
        std::memcpy(&sharp, words.data(), sizeof(sharp));
        const std::uint32_t sz = sharp.GetSize();
        const bool is_skeleton =
            sz != 864u && sz <= 16384u && (sz >= 640u || (sz >= 96u && (sz % 48u) == 0u));
        if (sharp.Valid() && sharp.GetStride() == 16 && is_skeleton) {
            return VsMotionBuf::Yes;
        }
    }
    return unknown ? VsMotionBuf::Unknown : VsMotionBuf::No;
}

} // namespace BbResources

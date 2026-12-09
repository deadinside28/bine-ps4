// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, render slice: descriptor words that live in constant tables in guest
// memory. The plan calls a V#/T#/S# reached through an S_LOAD from a user-data pointer a "table"
// descriptor; the old path's SRT walker copied those words into the flattened user data at draw
// time. This binder reads them from guest memory at bind time, so a v2 module can use the same
// Plan slot it uses for a descriptor held directly in the user data.
#pragma once

#include <array>
#include <span>

#include "common/types.h"
#ifndef BINE_TASK1_STANDALONE_TEST
#include "render/shader_v2.h"
#endif

namespace Vulkan::V2BindTables {

/// A v2 SRT root table stage A copied before the constant engine could replace it: `root` is the
/// user-data register pair that pointed at it, `data` the bytes in ordinary memory (the packet's
/// own copy), `size` how many of them stage A captured. Stage B reads these words instead of the
/// live guest memory the game has rewritten by then.
struct StagedTable {
    u32 root;
    const u8* data;
    u32 size;
};

/// The dwords of one v2 descriptor: immediate bits and flattened-user-data words as usual, and
/// table words read through the 64-bit pointer in the user data (the SRT walker's read). A table
/// word covered by `staged` is read from that snapshot (BB_V2_STAGEA_TABLES). False when a word
/// cannot be read (the caller binds an empty descriptor then, as a faulting walker load supplies
/// zero in the old path).
#ifndef BINE_TASK1_STANDALONE_TEST
[[nodiscard]] bool Resolve(const ShaderV2::DescriptorBinding& binding, std::span<const u32> flat,
                           std::array<u32, 8>& dwords,
                           std::span<const StagedTable> staged = {});
#endif

/// Copies a guest table range into `out` (bytes/4 words) at bind time, supplying zero for a word
/// whose address is not mapped. The old path's SRT walker copies the same values into the flat
/// buffer at draw time; binding the live range instead would let the GPU read words the game
/// rewrites for later draws.
void Snapshot(VAddr address, u32 bytes, std::span<u32> out);

/// Precomputed V# descriptor source plan for a StorageBuffer binding (BB_V2_READY_VSHARP_PLAN).
enum class VSharpPlanKind : u8 {
    Fallback = 0,
    DirectUd = 1,
    DirectUdContig = 2,
    OneLevelSrt = 3,
};

struct VSharpPlan {
    u16 descriptor_idx = 0;
    u16 table_index = 0;
    VSharpPlanKind kind = VSharpPlanKind::Fallback;
    u8 count = 0;
    u8 root = 0;
    u32 offset = 0;
};

#ifndef BINE_TASK1_STANDALONE_TEST
[[nodiscard]] VSharpPlan BuildVSharpPlan(const ShaderV2::DescriptorBinding& binding,
                                         u16 descriptor_idx) noexcept;

[[nodiscard]] bool ResolveVSharpPlan(const VSharpPlan& plan,
                                     const ShaderV2::DescriptorBinding& binding,
                                     std::span<const u32> flat, std::array<u32, 8>& dwords,
                                     std::span<const StagedTable> staged = {}) noexcept;
#endif

/// BB_MAPPED_RANGE_CACHE (default 1): fast interval + MRU mapped-range query for guest tables.
[[nodiscard]] bool QueryIsMappedFast(VAddr address, u32 bytes) noexcept;
void ResetMappedRangeCacheForTest() noexcept;

} // namespace Vulkan::V2BindTables

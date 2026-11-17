// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_INDEX_BLOCK: one Ready stage's whole index block (8 image + 8 sampler u16, the
// push block's four u32 halves), keyed by the stage variant and the T#/S# values the module
// reads, not by the ring address the constant engine rewrites. The words are exactly the ones
// the walk would pass to the match and the host mirror (inline user-data words plus the trapped
// table digests the material memo already computes), so a hit reproduces the walk's answer
// without visiting a single descriptor: 32 bytes are copied into the push block instead.
//
// The block is only a hint: its key must match, its epoch must be the draw's table epoch and the
// mirror's generation must be the one the block was taken at. Anything else is a miss and the
// caller runs the ordinary walk.
#pragma once

#include <array>
#include <span>

#include "common/types.h"
#include "render/v2_material_memo.h"

namespace Vulkan::V2Ready {

/// The env switch (BB_V2_READY_INDEX_BLOCK=1, read once): off by default.
[[nodiscard]] bool IndexBlockWanted() noexcept;

/// The identity of one stage's block: the user-data words its image/sampler descriptors read
/// inline and the digests of the tables they read through a pointer. Both halves are the
/// material memo's key halves, so a table rewrite by the game stales the block only when the
/// bytes the descriptors name actually changed.
struct IndexBlockKey {
    u64 flat_hash = 0;
    u64 table_hash = 0;

    [[nodiscard]] bool operator==(const IndexBlockKey&) const = default;
};

/// False when the stage cannot be identified from its words (a root outside the write traps, a
/// table word with no digest): the caller must walk and must not remember an answer.
[[nodiscard]] bool ComputeIndexBlockKey(u64 pgm_hash, bool force_degamma, u16 inline_mask,
                                        u16 table_mask,
                                        std::span<const MaterialTableSpan> spans,
                                        std::span<const u32> flat, IndexBlockKey& out);

/// What a remembered block answers: the stage's packed index words plus the telemetry and
/// counters a walk would have produced, so a hit keeps the draw's counters exact.
struct IndexBlockAnswer {
    std::array<u32, 4> image{};
    std::array<u32, 4> sampler{};
    u16 pushed = 0;
    u16 fb_resolve = 0;
    u16 fb_match = 0;
    u16 fb_lookup = 0;
    u16 entries = 0;
    u16 scanned = 0;
};

/// Why a recall did not hit: a miss is a key that was never remembered, a stale block is one that
/// was remembered but belongs to another table epoch or another mirror generation (the caller
/// re-walks either way; the split only says which invalidation fired).
enum class IndexBlockResult : u8 { Miss, Hit, StaleEpoch, StaleGeneration };

/// A hit only when the key, the draw's table epoch and the mirror's generation all match the
/// remembered ones (the same rule the per-entry memo uses: an index from another mirror state is
/// never reused).
[[nodiscard]] IndexBlockResult RecallIndexBlock(u64 pgm_hash, const IndexBlockKey& key, u32 epoch,
                                                u64 generation,
                                                IndexBlockAnswer& out) noexcept;
void RememberIndexBlock(u64 pgm_hash, const IndexBlockKey& key, u32 epoch, u64 generation,
                        const IndexBlockAnswer& answer) noexcept;

/// Unit-test hook: this thread forgets every remembered block.
void ForgetIndexBlockForTest() noexcept;

} // namespace Vulkan::V2Ready

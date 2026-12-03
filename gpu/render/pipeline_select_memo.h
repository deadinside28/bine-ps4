// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: the register half of the remembered pipeline selection (PipelineCache::
// TryRememberedSelection; the other half: each stage's program hash and specialization checked
// again).
//
// Selecting a pipeline rebuilt its key from the registers, looked up each stage's program and
// compared its permutations on every draw: 40 % of the GPU command thread in Bloodborne on a
// Steam Deck. A frame returns to the same register states again and again (each pass, each
// material), with changes mostly where selection does not look (user data, viewports, scissors,
// draw parameters). This keeps a 128-bit hash of the registers selection reads, updated for the
// blocks written since the last draw (RegDirty), as the key of remembered selections.
//
// BB_PIPELINE_MEMO=0: off; =2: checking (every remembered selection is also made in full and
// compared, mismatches printed).
#pragma once

#include <array>
#include <bitset>
#include <memory>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"

namespace Vulkan {

class RegsState {
public:
    /// 0 off, 1 on, 2 checking.
    [[nodiscard]] static int Mode();

    struct Key {
        u64 low = 0, high = 0;
        bool operator==(const Key&) const = default;
    };

    explicit RegsState(const Gcn::Regs& regs);

    /// Blocks a packet carried to the recording thread (written since the packet before).
    void Accumulate(const Gcn::RegDirty& dirty);
    /// Everything counts as changed (the recording thread's copy was resynchronized).
    void Invalidate() {
        valid = false;
    }
    /// The key of the registers as they are now; `pending`: the blocks written for this draw.
    Key Update(const Gcn::Regs& regs, const Gcn::RegDirty& pending);

private:
    static constexpr size_t BitWords = (Gcn::RegDirty::NumBlocks + 63) / 64;
    using BlockMask = std::array<u64, BitWords>;

    struct alignas(16) SpecialBlockMask {
        std::array<u32, Gcn::RegDirty::BlockWords> keep{};
        std::array<u32, Gcn::RegDirty::BlockWords> flag{};
    };

    Key BlockKey(const Gcn::Regs& regs, size_t block) const;
    void CanonicalizeBlock(const Gcn::Regs& regs, size_t block, u32* out_words) const noexcept;

    std::unique_ptr<Key[]> blocks;           ///< per block: its hash, mixed with its index
    std::bitset<Gcn::RegDirty::NumBlocks> changed;
    std::bitset<Gcn::Regs::NumRegs> ignored; ///< words selection does not read
    std::bitset<Gcn::Regs::NumRegs> as_flag; ///< addresses selection only tests for zero
    // The same per block, one bit a word (BlockKey reads these, not the bitsets).
    std::unique_ptr<u32[]> ignore_masks, flag_masks;
    /// The registers as last hashed (canonicalized when BB_PIPELINE_MEMO_FAST=1).
    std::unique_ptr<u32[]> hashed;
    std::unique_ptr<u32[]> default_canon;
    std::unique_ptr<Key[]> default_blocks;
    std::unique_ptr<s16[]> special_block_idx;
    std::vector<SpecialBlockMask> special_masks;
    BlockMask significant_mask{};
    BlockMask non_default_mask{};
    BlockMask reset_always_mask{};
    Key default_sum{};
    size_t stage_enable_word = 0, ls_hs_config_word = 0;
    size_t polygon_ctl_word = 0, prim_type_word = 0, target_mask_word = 0;
    size_t stage_enable_block = 0, ls_hs_config_block = 0;
    size_t polygon_ctl_block = 0, prim_type_block = 0, target_mask_block = 0;
    Key sum{};                               ///< the key: the sum of the blocks' keys
    bool valid = false;
    bool reset_seen = false; ///< a CLEAR_STATE since the last update

public:
    u64 resets = 0; ///< statistics: updates after a CLEAR_STATE
    u64 blocks_seen = 0, blocks_hashed = 0; ///< statistics: blocks looked at, hashed again
};

} // namespace Vulkan

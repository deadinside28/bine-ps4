// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport BB_LAYER_MEMORY: the pure parts of copy-back and promotion, split out so a test can
// check them without a GPU (tests/test_layer_copyback_plan.cpp). [from, from + size) is the GPU's
// data to copy back from a mirror; a copy goes through a buffer of the guest chunk holding the
// address, so a range crossing chunks is cut, and a piece with no mapping stays marked.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "common/types.h"

namespace BbLayer {

/// One piece of a copy-back. `copyable`: the whole piece lies in one guest mapping (a buffer
/// exists to copy through); the other pieces keep their GPU-modified marks for a later attempt.
struct CopyBackPiece {
    VAddr from = 0;
    u64 size = 0;
    bool copyable = false;
};

/// Splits [from, from + size) at the guest's mappings: `resolve(address, at_most)` returns how
/// many bytes from `address` lie in one mapping (0: none there). A piece whose mapping does not
/// start at `from` is not copied.
template <typename Resolve>
std::vector<CopyBackPiece> PlanCopyBack(VAddr from, u64 size, Resolve&& resolve) {
    std::vector<CopyBackPiece> pieces;
    for (VAddr at = from; at < from + size;) {
        const u64 left = from + size - at;
        const u64 have = resolve(at, left);
        // A hole is walked a page at a time: a mapping may start after it (the rest was lost to
        // the caller before), and the unmapped run stays one kept piece.
        const u64 take = have != 0 ? std::min(have, left) : std::min<u64>(left, 4096);
        if (!pieces.empty() && !pieces.back().copyable && have == 0 &&
            pieces.back().from + pieces.back().size == at) {
            pieces.back().size += take;
        } else {
            pieces.push_back({at, take, have != 0});
        }
        at += take;
    }
    return pieces;
}

/// A block is write-trappable only whole inside one writable (SCE_KERNEL_PROT_CPU_WRITE) mapping:
/// LayerArmTraps skips the others, and a copy there would go stale with no trap to send it back.
inline bool BlockTrapArmable(int bine_prot, std::uintptr_t bine_vma_end, VAddr bine_address,
                             u64 bine_block_size) {
    return (bine_prot & 0x2) != 0 && bine_vma_end >= bine_address + bine_block_size;
}

/// Whether a demotion that cannot wait for its copy-back may be deferred (the block stays in VRAM,
/// valid and trapped) instead of being called in place before the copy has run. Only where the
/// caller does not need it in place at once: a trap demotion (3), a copy-back request (4), an idle
/// (6) or unbound (7) block. A written binding or command write (0-2) goes on as before, its
/// uncopied bytes counted; unmap (5) does not copy at all.
inline bool DeferDemote(int bine_reason) {
    return bine_reason == 3 || bine_reason == 4 || bine_reason == 6 || bine_reason == 7;
}

} // namespace BbLayer

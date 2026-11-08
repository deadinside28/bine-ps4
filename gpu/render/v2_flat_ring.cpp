// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: stage A's flat user-data record of a v2 stage (Rasterizer::CollectV2FlatRecord).

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <vector>

#include "render/raster_internal.h"
#include "render/rasterizer.h"
#include "render/v2_flat_stats.h"
#include "render/vk_constant_ring.h"
#include "shader/info.h"
#include "shim/bbport_sections.h"

namespace Vulkan {

namespace {

/// The last record a stage put into the ring. A program's user data repeats from one draw to the
/// next far more often than the draw does, so identical words reuse the earlier slice (the ring
/// keeps it until the GPU is past the packet that reads it: ConstantRing::Reuse).
struct FlatRingMemo {
    const ConstantRing* ring = nullptr;
    u64 at = 0; ///< monotonic ring position of the copy
    u32 size = 0;
    std::vector<u32> words;
};

FlatRingMemo& MemoSlot(u32 sw_stage) {
    static thread_local std::array<FlatRingMemo, Shader::MaxStageTypes> slots;
    return slots[sw_stage];
}

} // namespace

void Rasterizer::CollectV2FlatRecord(
    const Shader::Info& stage, u64 alignment,
    boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS + 1>& out) {
    const auto flat = stage.FlatUserData();
    // At least the SGPR word the module may index, zero-filled: a descriptor range of zero bytes
    // is not a valid storage buffer.
    const size_t words = std::max<size_t>(flat.size(), Shader::NUM_USER_DATA_REGS);
    const u32 size = u32(words * sizeof(u32));
    const size_t bytes = flat.size() * sizeof(u32);
    FlatRingMemo& memo = MemoSlot(u32(stage.sw_stage));
    std::optional<u64> offset;
    if (memo.ring == constant_ring.get() && memo.size == size && memo.words.size() == flat.size() &&
        (bytes == 0 || std::memcmp(memo.words.data(), flat.data(), bytes) == 0)) {
        offset = constant_ring->Reuse(memo.at, size);
        if (offset && V2FlatStats::Enabled()) {
            V2FlatStats::reused.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!offset) {
        offset = constant_ring->Allocate(size, alignment);
        if (!offset) {
            memo.ring = nullptr;
            if (V2FlatStats::Enabled()) {
                V2FlatStats::stage_full.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        BB_SECTION(ARingCopy);
        if (BbSections::Enabled()) {
            BbSections::ring_copies.fetch_add(1, std::memory_order_relaxed);
            BbSections::ring_bytes.fetch_add(size, std::memory_order_relaxed);
        }
        u8* dst = constant_ring->Data(*offset);
        if (bytes != 0) {
            std::memcpy(dst, flat.data(), bytes);
        }
        std::memset(dst + bytes, 0, size - bytes);
        constant_ring->Flush(*offset, size);
        memo.ring = constant_ring.get();
        memo.at = constant_ring->LastAllocated();
        memo.size = size;
        memo.words.assign(flat.begin(), flat.end());
        if (V2FlatStats::Enabled()) {
            V2FlatStats::staged.fetch_add(1, std::memory_order_relaxed);
        }
    }
    out.push_back({FlatRingIndex, size, *offset, 0, 0, 0});
}

} // namespace Vulkan

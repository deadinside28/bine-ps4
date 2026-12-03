// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
// Lock-free TargetViewDirectory: 4096-slot striped seqlock flat hash directory of resolved
// color render targets and depth-stencil targets published by TextureCache, enabling worker
// command streams in the translation layer to handle 0x69 SET_CONTEXT_REG inline in primary
// command buffers without locking TextureCache on the read path.
#pragma once

#include <array>
#include <atomic>
#include <mutex>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan::Wave5 {

struct TargetViewEntry {
    u64 guest_addr = 0;
    u64 guest_size = 0;
    vk::Image image{};
    vk::ImageView image_view{};
    vk::Format format = vk::Format::eUndefined;
    u32 width = 0;
    u32 height = 0;
    u32 num_samples = 1;
    u32 base_mip_level = 0;
    u32 base_array_layer = 0;
    u32 layer_count = 1;
    bool is_depth = false;
    bool has_stencil = false;
    u64 generation = 0;
};

[[nodiscard]] bool TargetViewDirEnabled() noexcept;

/// RADV workaround (cb_mip flush on suspend/resume when baseMipLevel != 0): only mip-0 targets
/// with a valid VkImageView may participate in VK_RENDERING_SUSPENDING_BIT / RESUMING_BIT merging.
[[nodiscard]] inline bool CanMergeSuspendResumeTarget(const TargetViewEntry& e) noexcept {
    return e.base_mip_level == 0 && static_cast<bool>(e.image_view);
}

class TargetViewDirectory {
public:
    static constexpr u32 kNumSlots = 4096;
    static constexpr u32 kWays = 8;
    static constexpr u32 kNumSets = kNumSlots / kWays; // 512 sets
    static constexpr u32 kNumStripes = 64;
    static constexpr u32 kSetsPerStripe = kNumSets / kNumStripes;   // 8 sets / stripe
    static constexpr u32 kSlotsPerStripe = kSetsPerStripe * kWays;  // 64 slots / stripe
    static constexpr u32 kMaxReadRetries = 3;

    TargetViewDirectory() noexcept = default;
    TargetViewDirectory(const TargetViewDirectory&) = delete;
    TargetViewDirectory& operator=(const TargetViewDirectory&) = delete;

    // Lock-free read from worker threads (seqlock / striped flat hash table of 4096 slots, 0 mutex on read!)
    [[nodiscard]] bool Lookup(u64 guest_addr, vk::Format format, u32 width, u32 height,
                              bool is_depth, TargetViewEntry& out) const noexcept;

    // Publication / invalidation from the TextureCache side (under per-stripe lock + seqlock seq++)
    void Publish(const TargetViewEntry& entry) noexcept;
    void InvalidateAddress(u64 guest_addr) noexcept;
    void InvalidateRange(u64 begin, u64 end) noexcept;
    void Clear() noexcept;
    [[nodiscard]] u64 Epoch() const noexcept;

private:
    static constexpr u32 kPayloadWords = 9;
    static constexpr u64 kValidBit = 1ull << 63;

    struct Slot {
        std::atomic<u64> seq{0}; // even = stable; odd = writer updating
        std::array<std::atomic<u64>, kPayloadWords> words{};
    };

    struct alignas(64) Stripe {
        std::mutex mutex;
        std::atomic<u64> occupied_mask{0};
        std::array<u8, kSetsPerStripe> victim_clock{};
    };

    [[nodiscard]] static u32 SetIndexForAddress(u64 guest_addr) noexcept;
    static void ClearSlotLocked(Slot& slot) noexcept;

    std::array<Slot, kNumSlots> slots_{};
    std::array<Stripe, kNumStripes> stripes_{};
    std::atomic<u64> epoch_{0};
};

TargetViewDirectory& GlobalTargetViewDirectory() noexcept;

} // namespace Vulkan::Wave5

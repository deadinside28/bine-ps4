// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
#include "render/target_view_directory.h"

#include <bit>

#include "shim/bb_env.h"

namespace Vulkan::Wave5 {

namespace {

static_assert(sizeof(VkImage) == sizeof(u64), "VkImage handle must be 64-bit");
static_assert(sizeof(VkImageView) == sizeof(u64), "VkImageView handle must be 64-bit");
static_assert(TargetViewDirectory::kSlotsPerStripe == 64,
              "Each stripe must map 1:1 to a 64-bit occupied_mask");

inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

[[nodiscard]] inline u64 PackHandleImage(vk::Image img) noexcept {
    return std::bit_cast<u64>(static_cast<VkImage>(img));
}

[[nodiscard]] inline vk::Image UnpackHandleImage(u64 raw) noexcept {
    return vk::Image{std::bit_cast<VkImage>(raw)};
}

[[nodiscard]] inline u64 PackHandleImageView(vk::ImageView view) noexcept {
    return std::bit_cast<u64>(static_cast<VkImageView>(view));
}

[[nodiscard]] inline vk::ImageView UnpackHandleImageView(u64 raw) noexcept {
    return vk::ImageView{std::bit_cast<VkImageView>(raw)};
}

[[nodiscard]] inline u64 PackWord4(vk::Format format, u32 width) noexcept {
    return static_cast<u64>(static_cast<u32>(format)) | (static_cast<u64>(width) << 32);
}

[[nodiscard]] inline u64 PackWord5(u32 height, u32 num_samples) noexcept {
    return static_cast<u64>(height) | (static_cast<u64>(num_samples) << 32);
}

[[nodiscard]] inline u64 PackWord6(u32 base_mip_level, u32 base_array_layer) noexcept {
    return static_cast<u64>(base_mip_level) | (static_cast<u64>(base_array_layer) << 32);
}

[[nodiscard]] inline u64 PackWord7(u32 layer_count, bool is_depth, bool has_stencil,
                                   u64 valid_bit) noexcept {
    return static_cast<u64>(layer_count) |
           (static_cast<u64>(is_depth ? 1u : 0u) << 32) |
           (static_cast<u64>(has_stencil ? 1u : 0u) << 33) |
           valid_bit;
}

} // namespace

bool TargetViewDirEnabled() noexcept {
    return bb_env_cached_bool("BB_TARGET_VIEW_DIR", 1) != 0;
}

u32 TargetViewDirectory::SetIndexForAddress(u64 guest_addr) noexcept {
    u64 x = guest_addr ^ (guest_addr >> 12);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= (x >> 31);
    return static_cast<u32>(x & (kNumSets - 1u));
}

void TargetViewDirectory::ClearSlotLocked(Slot& slot) noexcept {
    const u64 odd = slot.seq.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    for (auto& w : slot.words) {
        w.store(0ull, std::memory_order_release);
    }
    slot.seq.store(odd + 1u, std::memory_order_release);
}

bool TargetViewDirectory::Lookup(u64 guest_addr, vk::Format format, u32 width, u32 height,
                                 bool is_depth, TargetViewEntry& out) const noexcept {
    if (guest_addr == 0 || !TargetViewDirEnabled()) {
        return false;
    }

    const u32 set_idx = SetIndexForAddress(guest_addr);
    const u32 base_slot = set_idx * kWays;
    const u64 wanted_w4 = PackWord4(format, width);
    const u32 wanted_depth_bit = is_depth ? 1u : 0u;

    for (u32 way = 0; way < kWays; ++way) {
        const Slot& slot = slots_[base_slot + way];
        bool slot_settled = false;

        for (u32 retry = 0; retry < kMaxReadRetries; ++retry) {
            const u64 s1 = slot.seq.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0u) {
                CpuRelax();
                continue;
            }
            if (s1 == 0u) {
                slot_settled = true;
                break;
            }

            std::array<u64, kPayloadWords> snap{};
            for (u32 i = 0; i < kPayloadWords; ++i) {
                snap[i] = slot.words[i].load(std::memory_order_acquire);
            }

            const u64 s2 = slot.seq.load(std::memory_order_acquire);
            if (s2 != s1) {
                CpuRelax();
                continue;
            }

            slot_settled = true;
            if ((snap[7] & kValidBit) == 0u) {
                break;
            }
            if (snap[0] != guest_addr || snap[4] != wanted_w4 ||
                static_cast<u32>(snap[5]) != height ||
                static_cast<u32>((snap[7] >> 32) & 1u) != wanted_depth_bit) {
                break;
            }

            out.guest_addr = snap[0];
            out.guest_size = snap[1];
            out.image = UnpackHandleImage(snap[2]);
            out.image_view = UnpackHandleImageView(snap[3]);
            out.format = static_cast<vk::Format>(static_cast<u32>(snap[4]));
            out.width = static_cast<u32>(snap[4] >> 32);
            out.height = static_cast<u32>(snap[5]);
            out.num_samples = static_cast<u32>(snap[5] >> 32);
            out.base_mip_level = static_cast<u32>(snap[6]);
            out.base_array_layer = static_cast<u32>(snap[6] >> 32);
            out.layer_count = static_cast<u32>(snap[7]);
            out.is_depth = ((snap[7] >> 32) & 1u) != 0u;
            out.has_stencil = ((snap[7] >> 33) & 1u) != 0u;
            out.generation = snap[8];
            return true;
        }

        if (!slot_settled) {
            // Contended writer on this set after kMaxReadRetries attempts: safely fall back.
            return false;
        }
    }

    return false;
}

void TargetViewDirectory::Publish(const TargetViewEntry& entry) noexcept {
    if (entry.guest_addr == 0 || !TargetViewDirEnabled()) {
        return;
    }

    const u32 set_idx = SetIndexForAddress(entry.guest_addr);
    const u32 stripe_idx = set_idx / kSetsPerStripe;
    const u32 set_in_stripe = set_idx % kSetsPerStripe;
    const u32 base_slot = set_idx * kWays;
    const u32 base_bit = set_in_stripe * kWays;

    const u64 packed_w4 = PackWord4(entry.format, entry.width);
    const u32 depth_bit = entry.is_depth ? 1u : 0u;

    Stripe& stripe = stripes_[stripe_idx];
    std::scoped_lock lk{stripe.mutex};

    const u64 new_epoch = epoch_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    const u64 gen = entry.generation != 0 ? entry.generation : new_epoch;

    u32 chosen_way = kWays;
    u32 first_empty_way = kWays;

    for (u32 way = 0; way < kWays; ++way) {
        const Slot& s = slots_[base_slot + way];
        const u64 w7 = s.words[7].load(std::memory_order_relaxed);
        if ((w7 & kValidBit) == 0u) {
            if (first_empty_way == kWays) {
                first_empty_way = way;
            }
            continue;
        }
        const u64 w0 = s.words[0].load(std::memory_order_relaxed);
        const u64 w4 = s.words[4].load(std::memory_order_relaxed);
        const u64 w5 = s.words[5].load(std::memory_order_relaxed);
        if (w0 == entry.guest_addr && w4 == packed_w4 &&
            static_cast<u32>(w5) == entry.height &&
            static_cast<u32>((w7 >> 32) & 1u) == depth_bit) {
            chosen_way = way;
            break;
        }
    }

    if (chosen_way == kWays) {
        if (first_empty_way < kWays) {
            chosen_way = first_empty_way;
        } else {
            chosen_way = stripe.victim_clock[set_in_stripe]++ & (kWays - 1u);
        }
    }

    const u64 bit_mask = 1ull << (base_bit + chosen_way);
    stripe.occupied_mask.store(stripe.occupied_mask.load(std::memory_order_relaxed) | bit_mask,
                               std::memory_order_release);

    Slot& dst = slots_[base_slot + chosen_way];
    const u64 odd = dst.seq.fetch_add(1u, std::memory_order_acq_rel) + 1u;

    dst.words[0].store(entry.guest_addr, std::memory_order_release);
    dst.words[1].store(entry.guest_size, std::memory_order_release);
    dst.words[2].store(PackHandleImage(entry.image), std::memory_order_release);
    dst.words[3].store(PackHandleImageView(entry.image_view), std::memory_order_release);
    dst.words[4].store(packed_w4, std::memory_order_release);
    dst.words[5].store(PackWord5(entry.height, entry.num_samples), std::memory_order_release);
    dst.words[6].store(PackWord6(entry.base_mip_level, entry.base_array_layer),
                       std::memory_order_release);
    dst.words[7].store(
        PackWord7(entry.layer_count, entry.is_depth, entry.has_stencil, kValidBit),
        std::memory_order_release);
    dst.words[8].store(gen, std::memory_order_release);

    dst.seq.store(odd + 1u, std::memory_order_release);
}

void TargetViewDirectory::InvalidateAddress(u64 guest_addr) noexcept {
    if (guest_addr == 0) {
        return;
    }

    const u32 set_idx = SetIndexForAddress(guest_addr);
    const u32 stripe_idx = set_idx / kSetsPerStripe;
    const u32 set_in_stripe = set_idx % kSetsPerStripe;
    const u32 base_slot = set_idx * kWays;
    const u32 base_bit = set_in_stripe * kWays;

    Stripe& stripe = stripes_[stripe_idx];
    const u64 set_mask = 0xFFull << base_bit;
    if ((stripe.occupied_mask.load(std::memory_order_acquire) & set_mask) == 0u) {
        return;
    }

    std::scoped_lock lk{stripe.mutex};
    u64 occ = stripe.occupied_mask.load(std::memory_order_relaxed);
    u64 cleared_bits = 0;

    for (u32 way = 0; way < kWays; ++way) {
        const u64 bit = 1ull << (base_bit + way);
        if ((occ & bit) == 0u) {
            continue;
        }
        Slot& slot = slots_[base_slot + way];
        const u64 w7 = slot.words[7].load(std::memory_order_relaxed);
        const u64 w0 = slot.words[0].load(std::memory_order_relaxed);
        if ((w7 & kValidBit) != 0u && w0 == guest_addr) {
            ClearSlotLocked(slot);
            cleared_bits |= bit;
        }
    }

    if (cleared_bits != 0u) {
        stripe.occupied_mask.store(occ & ~cleared_bits, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

void TargetViewDirectory::InvalidateRange(u64 begin, u64 end) noexcept {
    if (begin >= end) {
        return;
    }

    bool any_cleared = false;
    for (u32 stripe_idx = 0; stripe_idx < kNumStripes; ++stripe_idx) {
        Stripe& stripe = stripes_[stripe_idx];
        if (stripe.occupied_mask.load(std::memory_order_acquire) == 0u) {
            continue;
        }

        std::scoped_lock lk{stripe.mutex};
        const u64 occ = stripe.occupied_mask.load(std::memory_order_relaxed);
        if (occ == 0u) {
            continue;
        }

        u64 iter = occ;
        u64 cleared_bits = 0;
        const u32 stripe_base_slot = stripe_idx * kSlotsPerStripe;

        while (iter != 0u) {
            const u32 local_idx = static_cast<u32>(std::countr_zero(iter));
            iter &= (iter - 1u);

            Slot& slot = slots_[stripe_base_slot + local_idx];
            const u64 w7 = slot.words[7].load(std::memory_order_relaxed);
            if ((w7 & kValidBit) == 0u) {
                cleared_bits |= (1ull << local_idx);
                continue;
            }
            const u64 entry_begin = slot.words[0].load(std::memory_order_relaxed);
            const u64 raw_size = slot.words[1].load(std::memory_order_relaxed);
            const u64 eff_size = raw_size > 0u ? raw_size : 1ull;
            const u64 entry_end =
                (eff_size > ~u64{0} - entry_begin) ? ~u64{0} : (entry_begin + eff_size);

            if (entry_begin < end && begin < entry_end) {
                ClearSlotLocked(slot);
                cleared_bits |= (1ull << local_idx);
                any_cleared = true;
            }
        }

        if (cleared_bits != 0u) {
            stripe.occupied_mask.store(occ & ~cleared_bits, std::memory_order_release);
        }
    }

    if (any_cleared) {
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

void TargetViewDirectory::Clear() noexcept {
    bool any_cleared = false;
    for (u32 stripe_idx = 0; stripe_idx < kNumStripes; ++stripe_idx) {
        Stripe& stripe = stripes_[stripe_idx];
        if (stripe.occupied_mask.load(std::memory_order_acquire) == 0u) {
            continue;
        }

        std::scoped_lock lk{stripe.mutex};
        u64 iter = stripe.occupied_mask.load(std::memory_order_relaxed);
        if (iter == 0u) {
            continue;
        }

        const u32 stripe_base_slot = stripe_idx * kSlotsPerStripe;
        while (iter != 0u) {
            const u32 local_idx = static_cast<u32>(std::countr_zero(iter));
            iter &= (iter - 1u);
            ClearSlotLocked(slots_[stripe_base_slot + local_idx]);
            any_cleared = true;
        }
        stripe.occupied_mask.store(0ull, std::memory_order_release);
        stripe.victim_clock.fill(0u);
    }

    if (any_cleared) {
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

u64 TargetViewDirectory::Epoch() const noexcept {
    return epoch_.load(std::memory_order_acquire);
}

TargetViewDirectory& GlobalTargetViewDirectory() noexcept {
    static TargetViewDirectory directory{};
    return directory;
}

} // namespace Vulkan::Wave5

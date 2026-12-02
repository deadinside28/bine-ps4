// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: MPL-2.0
// O(1) consteval register dirty classification table and per-slot user-data dependency masks
// for the bine-ps4 translation layer's direct Vulkan recorder.
#pragma once

#include <array>
#include <cstdint>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/game_vk_state.h"
#include "shim/bb_env.h"

namespace Vulkan::GameVkDirect {

/// Dirty-state bitmask accumulated on DcbStream / HookDirectStream between draws.
/// VS and PS user-data slots are tracked at 1-slot granularity (dirty_vs_ud_slots /
/// dirty_ps_ud_slots) so changing a flat/BDA CBV slot does not invalidate material identity.
namespace DirtyFlags {
inline constexpr u32 kNone        = 0u;
inline constexpr u32 kPrograms    = 1u << 0; ///< SPI_SHADER_PGM_LO/HI/RSRC*, VGT_SHADER_STAGES_EN
inline constexpr u32 kStaticRegs  = 1u << 1; ///< Static pipeline/module registers in kSnapshotRanges
inline constexpr u32 kDynamicRegs = 1u << 2; ///< Dynamic snapshot registers (viewport/scissor/cull/depth/blend)
inline constexpr u32 kPassTargets = 1u << 3; ///< CB_COLOR*, DB_Z_INFO..SLICE, DB_RENDER_CONTROL, CB_TARGET_MASK
inline constexpr u32 kVsUd        = 1u << 4; ///< SPI_SHADER_USER_DATA_VS_0..15 (0x2C4C..0x2C5B)
inline constexpr u32 kPsUd        = 1u << 5; ///< SPI_SHADER_USER_DATA_PS_0..15 (0x2C0C..0x2C1B)
inline constexpr u32 kAuxUd       = 1u << 6; ///< GS/ES/HS/LS USER_DATA_0..15
inline constexpr u32 kIndexState  = 1u << 7; ///< VGT_DMA_BASE/HI, VGT_DMA_MAX_SIZE, VGT_DMA_INDEX_TYPE, VGT_INDX_OFFSET
inline constexpr u32 kInstances   = 1u << 8; ///< VGT_NUM_INSTANCES
inline constexpr u32 kAll         = 0x1FFu;

/// Bits that unconditionally invalidate pipeline/material identity (VS/PS UD slots are checked
/// separately against per-entry material dependency masks).
inline constexpr u32 kMaterialMask = kPrograms | kStaticRegs | kPassTargets | kAuxUd;
} // namespace DirtyFlags

/// Compact 4-byte per-register metadata stored in .rodata (kRegDirtyInfoTable[Gcn::Regs::NumRegs]).
struct RegDirtyInfo {
    static constexpr u8 kInSnapshot    = 1u << 0;
    static constexpr u8 kHasStaticMask = 1u << 1;
    static constexpr u8 kIsTargetHint  = 1u << 2;
    static constexpr u8 kIsPgmLo       = 1u << 3;
    static constexpr u8 kIsPgmHi       = 1u << 4;
    static constexpr u8 kIsStageEn     = 1u << 5;
    static constexpr u8 kIsVsUd        = 1u << 6;
    static constexpr u8 kIsPsUd        = 1u << 7;

    u16 dirty_flags = 0;
    u8 flags = 0;
    u8 ud_slot = 0xFFu;

    [[nodiscard]] constexpr bool InSnapshot() const noexcept {
        return (flags & kInSnapshot) != 0;
    }
    [[nodiscard]] constexpr bool HasStaticMask() const noexcept {
        return (flags & kHasStaticMask) != 0;
    }
    [[nodiscard]] constexpr bool IsTargetHint() const noexcept {
        return (flags & kIsTargetHint) != 0;
    }
    [[nodiscard]] constexpr bool IsPgmLo() const noexcept {
        return (flags & kIsPgmLo) != 0;
    }
    [[nodiscard]] constexpr bool IsPgmHi() const noexcept {
        return (flags & kIsPgmHi) != 0;
    }
    [[nodiscard]] constexpr bool IsStageEn() const noexcept {
        return (flags & kIsStageEn) != 0;
    }
    [[nodiscard]] constexpr bool IsVsUd() const noexcept {
        return (flags & kIsVsUd) != 0;
    }
    [[nodiscard]] constexpr bool IsPsUd() const noexcept {
        return (flags & kIsPsUd) != 0;
    }
};
static_assert(sizeof(RegDirtyInfo) == 4);

namespace Detail {

[[nodiscard]] consteval bool IsTargetHintRegConst(u32 word) noexcept {
    if (word == 0xA010u) {
        return true;
    }
    if (word >= 0xA318u && word < 0xA390u) {
        const u32 offset = word - 0xA318u;
        return (offset % 0xFu) == 0u || (offset % 0xFu) == 7u;
    }
    return false;
}

[[nodiscard]] consteval bool IsPassTargetRegConst(u32 word) noexcept {
    return word == 0xA000u || (word >= 0xA010u && word < 0xA018u) || word == 0xA08Eu ||
           (word >= 0xA318u && word < 0xA390u);
}

[[nodiscard]] consteval std::array<RegDirtyInfo, Gcn::Regs::NumRegs>
BuildRegDirtyInfoTable() noexcept {
    std::array<RegDirtyInfo, Gcn::Regs::NumRegs> table{};

    // 1. Mark all kSnapshotRanges words.
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 w = range.first; w < range.last; ++w) {
            RegDirtyInfo& info = table[w];
            info.flags |= RegDirtyInfo::kInSnapshot;
            const bool has_static =
                StaticSeedWordMask(w, true) != 0u || StaticSeedWordMask(w, false) != 0u;
            if (has_static) {
                info.flags |= RegDirtyInfo::kHasStaticMask;
                info.dirty_flags |= u16(DirtyFlags::kStaticRegs);
            } else {
                info.dirty_flags |= u16(DirtyFlags::kDynamicRegs);
            }
            if (IsPassTargetRegConst(w)) {
                info.dirty_flags |= u16(DirtyFlags::kPassTargets);
            }
            if (IsTargetHintRegConst(w)) {
                info.flags |= RegDirtyInfo::kIsTargetHint;
            }
        }
    }

    // 2. VGT_SHADER_STAGES_EN (0xA2D5): affects both programs and static pipeline state.
    table[0xA2D5u].flags |= RegDirtyInfo::kIsStageEn;
    table[0xA2D5u].dirty_flags |= u16(DirtyFlags::kPrograms | DirtyFlags::kStaticRegs);

    // 3. Graphics SH stages: PS (0), VS (1), GS (2), ES (3), HS (4), LS (5).
    for (u32 stage = 0; stage < 6; ++stage) {
        const u32 pgm_base = 0x2C08u + stage * 0x40u;
        table[pgm_base + 0u].flags |= RegDirtyInfo::kIsPgmLo;
        table[pgm_base + 0u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 1u].flags |= RegDirtyInfo::kIsPgmHi;
        table[pgm_base + 1u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 2u].dirty_flags |= u16(DirtyFlags::kPrograms); // RSRC1
        table[pgm_base + 3u].dirty_flags |= u16(DirtyFlags::kPrograms); // RSRC2

        const u32 ud_base = pgm_base + 4u; // 0x2C0C + stage * 0x40
        for (u32 slot = 0; slot < 16u; ++slot) {
            RegDirtyInfo& info = table[ud_base + slot];
            info.ud_slot = u8(slot);
            if (stage == 0u) {
                info.flags |= RegDirtyInfo::kIsPsUd;
                info.dirty_flags |= u16(DirtyFlags::kPsUd);
            } else if (stage == 1u) {
                info.flags |= RegDirtyInfo::kIsVsUd;
                info.dirty_flags |= u16(DirtyFlags::kVsUd);
            } else {
                info.dirty_flags |= u16(DirtyFlags::kAuxUd);
            }
        }
    }

    // 4. Index buffer and instance count registers.
    table[0xA102u].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_INDX_OFFSET
    table[0xA1F9u].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_BASE_HI
    table[0xA1FAu].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_BASE
    table[0xA29Eu].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_MAX_SIZE
    table[0xA29Fu].dirty_flags |= u16(DirtyFlags::kIndexState); // VGT_DMA_INDEX_TYPE
    table[0xC24Du].dirty_flags |= u16(DirtyFlags::kInstances);  // VGT_NUM_INSTANCES

    return table;
}

} // namespace Detail

/// O(1) register classification table in .rodata (53248 * 4 = 208 KiB, zero TLS).
inline constexpr std::array<RegDirtyInfo, Gcn::Regs::NumRegs> kRegDirtyInfoTable =
    Detail::BuildRegDirtyInfoTable();

/// BB_GAME_VK_DIRECT_REG_TABLE (default 1, =0 falls back to legacy multi-pass classification).
[[nodiscard]] inline bool RegTableFastEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_REG_TABLE");
    return on;
}

/// Applies dirty flags and per-slot VS/PS UD dirty bits from one register classification entry.
inline void AccumulateRegDirty(const RegDirtyInfo& info, u32& dirty_flags, u16& dirty_vs_ud,
                               u16& dirty_ps_ud) noexcept {
    dirty_flags |= info.dirty_flags;
    if (info.IsVsUd()) {
        dirty_vs_ud |= u16(1u << info.ud_slot);
    } else if (info.IsPsUd()) {
        dirty_ps_ud |= u16(1u << info.ud_slot);
    }
}

/// Three-level user-data slot dependency masks stored on a DrawCache::Entry so pure flat/BDA CBV
/// address updates never invalidate material identity or vertex-input bindings.
struct UdDependencyMasks {
    u16 vs_material_mask = 0xFFFFu; ///< Level A: VS UD slots affecting material_hash / VkPipeline
    u16 ps_material_mask = 0xFFFFu; ///< Level A: PS UD slots affecting material_hash / VkPipeline
    u16 vs_vb_mask = 0xFFFFu;       ///< Level B: VS UD slots affecting HwVertexInputDesc / VB table
    u16 vs_row_mask = 0xFFFFu;      ///< Level C: VS UD slots read by prep_row / BuildFlatRow
    u16 ps_row_mask = 0xFFFFu;      ///< Level C: PS UD slots read by prep_row / BuildFlatRow
    bool has_aux_stage = false;     ///< True if HS/DS/GS stages are active (fallback to full check)
    bool has_external_table = false; ///< True if SRT/indirect table pointers participate in material
};

} // namespace Vulkan::GameVkDirect

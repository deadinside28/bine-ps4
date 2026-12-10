// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 6 Task 2 (BB_GNM_HLE_DIRECT_REGS): Direct HLE libGnm register delta tracking without
// reverse PM4 packet parsing in the translation layer. Tracks per-DCB register writes behind
// a strict hle_synced_cmdptr watermark on the heap (0 bytes in PT_TLS) with automatic fallback
// to the PM4 decoder whenever guest code writes raw PM4 words directly into a DCB.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"

namespace BbGnmHle {

using CompactRegs = Gcn::Regs;

/// Returns true when BB_GNM_HLE_DIRECT_REGS=1 is active (default: false; =0 instant rollback).
/// Returns true when BB_GNM_HLE_DIRECT_REGS=1 (inlined 1-load fast path for hot GNM hooks).
extern std::atomic<int> g_gnm_hle_direct_regs_fast;
[[nodiscard]] bool InitGnmHleDirectRegsSlow() noexcept;

[[nodiscard]] inline bool GnmHleDirectRegsEnabled() noexcept {
    const int st = g_gnm_hle_direct_regs_fast.load(std::memory_order_relaxed);
    if (st >= 0) [[likely]] {
        return st != 0;
    }
    return InitGnmHleDirectRegsSlow();
}

/// Overrides BB_GNM_HLE_DIRECT_REGS for unit tests (-1 = read env, 0 = force off, 1 = force on).
__attribute__((visibility("default"))) void SetGnmHleDirectRegsForTest(int override_mode) noexcept;

/// Returns true when BB_GNM_HLE_REG_RUNS=1 is active (default: true; =0 rollback to RegWrite).
extern std::atomic<int> g_gnm_hle_reg_runs_fast;
[[nodiscard]] bool InitGnmHleRegRunsSlow() noexcept;

[[nodiscard]] inline bool GnmHleRegRunsEnabled() noexcept {
    const int st = g_gnm_hle_reg_runs_fast.load(std::memory_order_relaxed);
    if (st >= 0) [[likely]] {
        return st != 0;
    }
    return InitGnmHleRegRunsSlow();
}

/// Overrides BB_GNM_HLE_REG_RUNS for unit tests (-1 = read env, 0 = force off, 1 = force on).
__attribute__((visibility("default"))) void SetGnmHleRegRunsForTest(int override_mode) noexcept;

/// Compact single-dword register write entry (or special register op when reg_offset >= 0xF000).
/// Kept trivially default-constructible to avoid stack zero-initialization on hot paths.
struct RegWrite {
    u16 reg_offset;
    u32 value;
};
static_assert(std::is_trivial_v<RegWrite>);

/// Contiguous register run (or single-entry special RegOp when start_reg >= 0xF000).
/// Kept trivially default-constructible to avoid stack zero-initialization on hot paths.
struct RegRun {
    u16 start_reg;
    u16 count;
    u32 value_offset;
};
static_assert(std::is_trivial_v<RegRun>);

namespace RegOp {
inline constexpr u16 kLimitPm4Word = 0xD000u;
/// Writes VGT_DMA_BASE (0xA1FA) from Op::IndexBase (paired with kVgtDmaBaseHiByte).
inline constexpr u16 kIndexBaseLo = 0xF000u;
/// Updates low 8 bits of VGT_DMA_BASE_HI (0xA1F9): (old & ~0xFFu) | (value & 0xFFu).
inline constexpr u16 kVgtDmaBaseHiByte = 0xF001u;
/// Writes VGT_DMA_INDEX_TYPE (0xA29F) from Op::IndexType and notes index-type metadata.
inline constexpr u16 kIndexType = 0xF002u;
/// Writes VGT_NUM_INSTANCES (0xC24D) from Op::NumInstances and notes instance-count metadata.
inline constexpr u16 kNumInstances = 0xF003u;
/// Sets bit 0 of CP_STRMOUT_CNTL (0xC03F) from EVENT_WRITE(SoVgtStreamoutFlush).
inline constexpr u16 kStreamoutFlush = 0xF004u;
} // namespace RegOp

/// Optional CB/DB extent hint captured alongside setRenderTarget / setDepthRenderTarget.
struct GnmHleExtentHint {
    u8 slot = 0;
    u8 is_db = 0;
    u16 reserved = 0;
    u32 raw_extent = 0;
};

/// Extracts the unpadded CbDbExtent (`width | (height << 16)`) from a 14-dword guest
/// DepthRenderTarget (`m_size` at dword 12), falling back safely to macro-tile dimensions
/// from `DB_DEPTH_SIZE` (`target[6]`) when `has_unpadded_size` is false or `target[12]` is
/// zero / outside the padded tile envelope.
[[nodiscard]] inline u32 ExtractDepthRenderTargetExtent(
    const u32* target, bool has_unpadded_size = true) noexcept {
    if (target == nullptr) {
        return 0u;
    }
    const u32 tile_w = ((target[6] & 0x7FFu) + 1u) * 8u;
    const u32 tile_h = (((target[6] >> 11) & 0x7FFu) + 1u) * 8u;
    if (has_unpadded_size) {
        const u32 raw_size = target[12];
        const u32 unpadded_w = raw_size & 0xFFFFu;
        const u32 unpadded_h = raw_size >> 16;
        if (unpadded_w != 0u && unpadded_h != 0u && unpadded_w <= tile_w &&
            unpadded_h <= tile_h && unpadded_w * 2u > tile_w &&
            unpadded_h * 2u > tile_h) {
            return raw_size;
        }
    }
    return (tile_w & 0xFFFFu) | ((tile_h & 0xFFFFu) << 16);
}

/// Dirty-group bitflags for fast inspection of accumulated HLE state per DCB.
namespace HleDirtyGroup {
inline constexpr u32 kNone          = 0u;
inline constexpr u32 kVsUserData    = 1u << 0;
inline constexpr u32 kPsUserData    = 1u << 1;
inline constexpr u32 kCsUserData    = 1u << 2;
inline constexpr u32 kAuxUserData   = 1u << 3;
inline constexpr u32 kVsShader      = 1u << 4;
inline constexpr u32 kPsShader      = 1u << 5;
inline constexpr u32 kCsShader      = 1u << 6;
inline constexpr u32 kAuxShader     = 1u << 7;
inline constexpr u32 kPrimType      = 1u << 8;
inline constexpr u32 kIndexType     = 1u << 9;
inline constexpr u32 kIndexBase     = 1u << 10;
inline constexpr u32 kNumInstances  = 1u << 11;
inline constexpr u32 kViewport      = 1u << 12;
inline constexpr u32 kScissor       = 1u << 13;
inline constexpr u32 kColorTarget   = 1u << 14;
inline constexpr u32 kDepthTarget   = 1u << 15;
inline constexpr u32 kContextReg    = 1u << 16;
inline constexpr u32 kPredication   = 1u << 17;
} // namespace HleDirtyGroup

/// Compact fast-path summary of register groups modified in the current HLE window.
struct GnmHleRegDelta {
    u32 dirty_groups = HleDirtyGroup::kNone;
    u16 vs_ud_mask = 0;
    u16 ps_ud_mask = 0;
    u16 cs_ud_mask = 0;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<u32, 16> cs_ud{};
    u64 vs_pgm = 0;
    u64 ps_pgm = 0;
    u64 cs_pgm = 0;
    u32 vgt_primitive_type = 0;
    u32 index_type = 0;
    u64 index_base = 0;
    u32 num_instances = 1;
    std::array<u64, 8> cb_bases{};
    u8 cb_dirty_mask = 0;
    u64 db_base = 0;
    bool db_dirty = false;
    std::array<u32, 8> viewport0{};
    bool viewport0_dirty = false;
    u32 scissor_tl = 0;
    u32 scissor_br = 0;
    bool scissor_dirty = false;
    bool predicated = false;
    bool has_predication = false;
    bool has_target_hint_reg = false;
    bool has_strmout_flush = false;
    std::array<GnmHleExtentHint, 9> extents{};
    u32 extent_count = 0;

    void Clear() noexcept { *this = GnmHleRegDelta{}; }
};

/// Telemetry counters for BB_GNM_HLE_DIRECT_REGS.
struct GnmHleDirectStats {
    u64 hle_draws_zero_pm4 = 0;
    u64 hle_draws_partial_pm4 = 0;
    u64 hle_draws_full_pm4 = 0;
    u64 hle_pm4_dwords_skipped = 0;
};

/// Stream-integration slice returned to GameVkRecorder so optional raw PM4 prefixes/tails and
/// contiguous HLE deltas execute in exact program order while keeping DcbStream metadata synced.
struct ConsumedDirectSlice {
    bool hle_applied = false;
    u64 pm4_prefix_begin = 0;
    u64 pm4_prefix_end = 0;
    u64 hle_begin = 0;
    u64 hle_end = 0;
    u64 pm4_fallback_begin = 0;
    u64 pm4_fallback_end = 0;
    u32 hle_dwords = 0;
    GnmHleRegDelta delta_meta{};
};

/// Per-DCB direct HLE state and static hot-path entrypoints (heap-backed, 0 bytes in PT_TLS).
struct __attribute__((visibility("default"))) GnmHleDirectState {
    static constexpr u32 kInlineWrites = 192u;
    static constexpr u32 kInlineRuns = 96u;

    u64 dcb_ptr = 0;
    u64 dcb_base = 0;
    u64 raw_prefix_begin = 0;
    u64 raw_prefix_end = 0;
    u64 seg_begin_cmdptr = 0;
    u64 hle_synced_cmdptr = 0;
    u32 seq = 0;
    u32 hle_covered_dwords = 0;
    bool hle_valid = true;

    GnmHleRegDelta reg_delta{};
    struct RunStorage {
        std::array<RegRun, kInlineRuns> inline_runs;
        std::array<u32, kInlineWrites> inline_values;
    };
    union InlineStorage {
        std::array<RegWrite, kInlineWrites> inline_writes{};
        RunStorage runs;
        constexpr InlineStorage() noexcept : inline_writes{} {}
    };
    InlineStorage inline_storage;
    u32 inline_count = 0;
    u32 inline_run_count = 0;
    u32 inline_val_count = 0;
    std::vector<RegWrite> overflow_writes{};
    std::vector<RegRun> overflow_runs{};
    std::vector<u32> overflow_values{};

    void ClearWrites() noexcept {
        reg_delta.Clear();
        inline_count = 0;
        overflow_writes.clear();
        inline_run_count = 0;
        inline_val_count = 0;
        overflow_runs.clear();
        overflow_values.clear();
        hle_covered_dwords = 0;
    }

    [[nodiscard]] bool HasWrites() const noexcept {
        return inline_count != 0 || !overflow_writes.empty() || inline_run_count != 0 ||
               !overflow_runs.empty() || reg_delta.has_predication;
    }

    // ---- Hot HLE Producer Entrypoints ---------------------------------------------------------

    /// Covers setVsharpInUserData, setTsharpInUserData, setSsharpInUserData,
    /// setConstantBufferInUserData, setPointerInUserData, setRwBufferInUserData,
    /// setRwTextureInUserData, setUserData, and setUserDataRegion across stages 0..6.
    static void OnSetShaderUserData(u64 dcb_ptr, u32 stage, u32 start_slot, const u32* dwords,
                                    u32 count, u32 packet_bytes = 0u) noexcept;

    static void OnSetPointerInUserData(u64 dcb_ptr, u32 stage, u32 start_slot, u64 gpu_addr,
                                       u32 packet_bytes = 16u) noexcept;

    static void OnSetPsShaderUsage(u64 dcb_ptr, const u32* input_table, u32 count,
                                   u32 packet_bytes = 0u) noexcept;

    /// Generic 4-word shader stage header setter (0=CS, 1=PS, 2=VS, 3=GS, 4=ES, 5=HS, 6=LS).
    static void OnSetShader(u64 dcb_ptr, u32 stage, u32 pgm_lo, u32 pgm_hi, u32 rsrc1, u32 rsrc2,
                            u32 packet_bytes) noexcept;

    static void OnSetVsShader(u64 dcb_ptr, const u32* vs_regs, u32 modifier, bool update,
                              u32 packet_bytes = 116u) noexcept;

    static void OnSetPsShader(u64 dcb_ptr, const u32* ps_regs, bool update, bool sdk350,
                              u32 packet_bytes = 160u) noexcept;

    static void OnSetCsShader(u64 dcb_ptr, const u32* cs_regs, u32 modifier = 0u,
                              u32 packet_bytes = 100u) noexcept;

    static void OnSetEsShader(u64 dcb_ptr, const u32* es_regs, u32 modifier,
                              u32 packet_bytes = 80u) noexcept;

    static void OnSetLsShader(u64 dcb_ptr, const u32* ls_regs, u32 modifier,
                              u32 packet_bytes = 92u) noexcept;

    static void OnSetPrimitiveType(u64 dcb_ptr, u32 prim_type, u32 packet_bytes = 12u) noexcept;

    static void OnSetIndexSize(u64 dcb_ptr, u32 index_size, u32 packet_bytes = 8u) noexcept;

    static void OnSetIndexBuffer(u64 dcb_ptr, u64 index_addr, u32 packet_bytes = 12u) noexcept;

    static void OnSetNumInstances(u64 dcb_ptr, u32 count, u32 packet_bytes = 8u) noexcept;

    static void OnSetViewport(u64 dcb_ptr, u32 vp_id, u32 dmin_bits, u32 dmax_bits,
                              const u32* scale, const u32* offset,
                              u32 packet_bytes = 48u) noexcept;

    static void OnSetScreenScissor(u64 dcb_ptr, s32 left, s32 top, s32 right, s32 bottom,
                                   u32 packet_bytes = 16u) noexcept;

    static void OnSetScreenScissorPacked(u64 dcb_ptr, u32 tl, u32 br,
                                         u32 packet_bytes = 16u) noexcept;

    static void OnSetRenderTarget(u64 dcb_ptr, u32 slot, const u32* target, u32 sdk,
                                  u32 packet_bytes = 0u) noexcept;

    static void OnSetDepthRenderTarget(u64 dcb_ptr, const u32* target,
                                       u32 packet_bytes = 0u) noexcept;

    static void OnSetContextReg(u64 dcb_ptr, u32 reg_offset, u32 value,
                                u32 packet_bytes = 12u) noexcept;

    static void OnSetContextRegPair(u64 dcb_ptr, u32 first_reg_offset, u32 v0, u32 v1,
                                    u32 packet_bytes = 16u) noexcept;

    static void OnSetContextRegRange(u64 dcb_ptr, u32 first_reg_offset, const u32* values,
                                     u32 count, u32 packet_bytes) noexcept;

    static void OnSetPredication(u64 dcb_ptr, u32 pred_op, u32 packet_bytes = 12u) noexcept;

    /// Advances hle_synced_cmdptr across known non-register HLE packets (e.g. CB inline slice
    /// allocations, prefetch hints, streamout flush, NOP padding) when currently synced.
    static void OnAdvanceNoReg(u64 dcb_ptr, u32 packet_bytes,
                               bool is_strmout_flush = false) noexcept;

    /// Synchronizes hle_synced_cmdptr past a draw or span boundary consumed by GameVkRecorder.
    static void NoteRangeConsumed(u64 dcb_ptr, u64 beginptr, u64 new_synced_cmdptr) noexcept;

    /// Resets per-DCB tracking state on DCB submission, reset, or buffer switch.
    static void ResetDcb(u64 dcb_ptr) noexcept;

    // ---- Consumer Entrypoints -----------------------------------------------------------------

    /// Applies accumulated RegWrite deltas directly to `target_regs` when BB_GNM_HLE_DIRECT_REGS=1
    /// and returns any remaining raw PM4 tail in `[out_pm4_fallback_begin, out_pm4_fallback_end)`.
    /// Returns true when the entire range up to `cmdptr_before_draw` was satisfied via HLE
    /// (`out_pm4_fallback_begin == out_pm4_fallback_end`).
    static bool ConsumeDirectDelta(u64 dcb_ptr, u64 cmdptr_before_draw, CompactRegs& target_regs,
                                   u64& out_pm4_fallback_begin,
                                   u64& out_pm4_fallback_end) noexcept;

    /// Applies a single RegWrite directly to `target_regs` (shared by standalone & stream paths).
    static void ApplyRegWriteToCompactRegs(CompactRegs& target_regs, RegWrite w) noexcept;

    /// Extracts the ordered HLE delta and raw PM4 prefix/tail ranges for GameVkRecorder::DcbStream.
    static bool ConsumeDirectDeltaForStream(u64 dcb_ptr, u64 stream_beginptr,
                                            u64 stream_walk_cursor, u64 target_cmdptr,
                                            bool is_draw, RegWrite* inline_out, u32 inline_cap,
                                            u32& out_inline_count,
                                            std::vector<RegWrite>& overflow_out,
                                            ConsumedDirectSlice& out_slice) noexcept;

    /// Extracts dense RegRun + flat values for GameVkRecorder::DcbStream when BB_GNM_HLE_REG_RUNS=1.
    static bool ConsumeDirectDeltaForStreamRuns(
        u64 dcb_ptr, u64 stream_beginptr, u64 stream_walk_cursor, u64 target_cmdptr, bool is_draw,
        RegRun* inline_runs_out, u32 inline_runs_cap, u32& out_inline_run_count,
        std::vector<RegRun>& overflow_runs_out, u32* inline_vals_out, u32 inline_vals_cap,
        u32& out_inline_val_count, std::vector<u32>& overflow_vals_out,
        ConsumedDirectSlice& out_slice) noexcept;

    // ---- Telemetry & Test Helpers -------------------------------------------------------------

    [[nodiscard]] static GnmHleDirectStats GetStats() noexcept;
    static void ResetStatsForTest() noexcept;
    static void ResetAllForTest() noexcept;
    static void Report() noexcept;
};

/// Free-function convenience alias matching TASK_2_DIRECT_HLE_NO_PM4.md specification.
inline bool ConsumeDirectDelta(u64 dcb_ptr, u64 cmdptr_before_draw, CompactRegs& target_regs,
                               u64& out_pm4_fallback_begin, u64& out_pm4_fallback_end) noexcept {
    return GnmHleDirectState::ConsumeDirectDelta(dcb_ptr, cmdptr_before_draw, target_regs,
                                                 out_pm4_fallback_begin, out_pm4_fallback_end);
}

[[nodiscard]] inline GnmHleDirectStats GetGnmHleDirectStats() noexcept {
    return GnmHleDirectState::GetStats();
}

} // namespace BbGnmHle

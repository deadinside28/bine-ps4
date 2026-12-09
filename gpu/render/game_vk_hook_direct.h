// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// R2 (BB_GAME_VK_DIRECT_HOOK_DIRECT) & Stage 1 Direct HLE (`gnm_commands.cpp`): direct DcbStream
// shadow/delta updates from `libSceGnm` hooks and `libSceGnmDriver` command writers, with
// automatic gap-fallback to PM4 WalkTo for any unhooked, inline, indirect, or rollover writes.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "common/types.h"
#include "cp/gnm_direct_tag.h"
#include "gcn/regs.h"
#include "render/game_vk_stream.h"

namespace Vulkan::GameVkDirect {

/// Magic word stored in word[1] of an 8-byte IT_NOP guard emitted by fast libGnm DCB replace.
inline constexpr u32 kReplacedPm4Magic = 0x6875BEEFu;

enum class HookDirectMode : u8 { Off, On, Verify };

[[nodiscard]] HookDirectMode GetHookDirectMode() noexcept;
[[nodiscard]] HookDirectMode ParseHookDirectModeForTest() noexcept;
[[nodiscard]] bool HookDirectEnabled() noexcept;
[[nodiscard]] bool HookDirectVerify() noexcept;
[[nodiscard]] bool HookDirectOn() noexcept;
void SetHookDirectModeForTest(int override_mode) noexcept; // -1 = env, 0 = Off, 1 = On, 2 = Verify

/// `BB_HOOK_DIRECT_AUTO_FALLBACK` (default 1; =0 rollback).
[[nodiscard]] bool HookDirectAutoFallbackEnabled() noexcept;
void SetHookDirectAutoFallbackForTest(int override_mode) noexcept; // -1 = env, 0 = off, 1 = on
[[nodiscard]] bool HookDirectAutoDisabled() noexcept;
void TriggerHookDirectAutoFallback(const char* reason, u64 detail_a = 0,
                                   u64 detail_b = 0) noexcept;
void ResetHookDirectAutoFallbackForTest() noexcept;
void RegisterHookDirectEnabledFlagPtr(int32_t* flag_ptr) noexcept;

/// `BB_HOOK_DIRECT_DEDUP_DRAW` (default 1; =0 rollback).
[[nodiscard]] bool HookDirectDedupDrawEnabled() noexcept;
void SetHookDirectDedupDrawForTest(int override_mode) noexcept; // -1 = env, 0 = off, 1 = on

/// `BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE` (default 1; =0 rollback).
[[nodiscard]] bool SkipNoopRtCloseEnabled() noexcept;
void SetSkipNoopRtCloseForTest(int override_mode) noexcept; // -1 = env, 0 = off, 1 = on

/// `BB_GAME_VK_DIRTY_FASTPATH` (default 1; =0 rollback): VKD3D-style per-span dirty-bitmask fast
/// path in `RecordDrawCore` (same-pipeline / same-dynamic / same-VB / same-UD).
[[nodiscard]] bool DirtyFastPathEnabled() noexcept;
void SetDirtyFastPathForTest(int override_mode) noexcept; // -1 = env, 0 = off, 1 = on

/// Fast bit-exact comparison of incoming RT/DB words against already-known `DcbStream::shadow`.
[[nodiscard]] bool IsNoopSetRenderTarget(const DcbStream& s, u32 slot, const u32* target,
                                         u32 sdk) noexcept;
[[nodiscard]] bool IsNoopSetDepthRenderTarget(const DcbStream& s, const u32* target) noexcept;
void NoteStreamCbExtent(const DcbStream& s, u32 slot, u32 raw_extent) noexcept;
void NoteStreamDbExtent(const DcbStream& s, u32 raw_extent) noexcept;
[[nodiscard]] bool StreamCbExtentDiffers(const DcbStream& s, u32 slot, u32 raw_extent) noexcept;
[[nodiscard]] bool StreamDbExtentDiffers(const DcbStream& s, u32 raw_extent) noexcept;

// Lightweight test inspection hooks (implemented in game_vk_recorder.cpp) for unit tests.
[[nodiscard]] DcbStream* FindThreadDcbStreamForTest(u64 dcb_ptr) noexcept;
[[nodiscard]] u64 GetThreadObservedDrawsForTest() noexcept;
[[nodiscard]] u64 GetNoCandidateRejectsForTest() noexcept;
void OpenSyntheticSpanForTest(u64 start_addr) noexcept;
[[nodiscard]] bool IsThreadSpanOpenForTest(u32* out_pending_dwords = nullptr) noexcept;
void ClearThreadSpanForTest() noexcept;
void InitHeadlessRecorderForTest() noexcept;
void ShutdownHeadlessRecorderForTest() noexcept;

void NoteHookDirectCoveredBytes(u64 bytes) noexcept;
void NoteHookDirectGapBytes(u64 bytes, u32 packets) noexcept;
void NoteHookDirectDraw(bool direct) noexcept;
void AddHookDirectBatchStats(u64 covered_bytes, u64 gap_bytes, u64 gap_packets,
                             u64 direct_draws, u64 fallback_draws) noexcept;

/// Process-wide R2 coverage & verify statistics, reported by GameVkDirect::Report().
struct HookDirectStats {
    u64 direct_draws = 0;
    u64 fallback_draws = 0;
    u64 covered_bytes = 0;
    u64 gap_bytes = 0;
    u64 gap_packets = 0;
    u64 uncovered_ops = 0;
    u64 verify_checks = 0;
    u64 verify_mismatches = 0;
    u64 verify_field_mismatches = 0;
};

[[nodiscard]] HookDirectStats GetHookDirectStats() noexcept;
void ResetHookDirectCountersForTest() noexcept;
void ReportHookDirect() noexcept;

/// Per-stream R2 state maintained alongside (or instead of) WalkTo. Heap-allocated only when
/// BB_GAME_VK_DIRECT_HOOK_DIRECT is enabled.
struct HookDirectStream {
    Gcn::Regs shadow{};
    CompactKnownMask known{};
    std::vector<u32> written_snapshot_words{};
    u64 seed_version = 0;
    u64 static_regs_version = 0;
    u64 non_program_static_version = 0;
    u64 dynamic_version = 0;
    u8 shader_reg_override_mask = 0;
    u32 dirty_flags = DirtyFlags::kAll;
    u16 dirty_vs_ud_slots = 0xFFFFu;
    u16 dirty_ps_ud_slots = 0xFFFFu;
    bool clear_state_seen = false;
    bool predicated = false;
    bool shadow_lost = false;
    bool initialized = false;
    u64 walk_begin = 0;
    u64 walk_end = 0;
    u64 expected_next_cmdptr = 0;
    SpanDeltaTracker delta{};
    u32 last_hook_id = 0;
    u64 last_hook_cmdptr = 0;

    [[nodiscard]] bool Has(u32 word) const noexcept {
        return known.Has(word);
    }
};

/// Synchronizes `hd` up to `cmdptr` by walking any uncovered gap [expected_next_cmdptr, cmdptr)
/// (or rollover/rewind) via PM4 decoding. Returns true when `cmdptr == expected_next_cmdptr`
/// (exact hit, 0 gap bytes walked).
bool SyncHookDirectTo(HookDirectStream& hd, const DcbStream* ref_stream, u64 beginptr, u64 endptr,
                      u64 cmdptr) noexcept;

/// Lightweight non-owning view of a stream's shadow + optional SpanDeltaTracker, shared
/// between HookDirectStream (Verify/Test) and DcbStream (On / Direct HLE mode).
struct HookDirectStateView {
    Gcn::Regs& shadow;
    CompactKnownMask& known;
    std::vector<u32>& written_snapshot_words;
    u64& seed_version;
    u64& static_regs_version;
    u64& dynamic_version;
    bool& clear_state_seen;
    bool& predicated;
    SpanDeltaTracker* delta = nullptr;
    u32* dirty_flags = nullptr;
    u16* dirty_vs_ud_slots = nullptr;
    u16* dirty_ps_ud_slots = nullptr;
    std::array<u64, 2>* dirty_lines = nullptr;
    u64* non_program_static_version = nullptr;
    u8* shader_reg_override_mask = nullptr;
    u64* pass_scale_version = nullptr;
};

/// Exact PM4 packet byte sizes matching `gnm_commands.cpp` and `libSceGnm` (`0` when invalid/variable).
[[nodiscard]] constexpr u32 VsShaderPacketBytes(const u32* vs_regs, u32 modifier) noexcept {
    if (vs_regs == nullptr || vs_regs[1] != 0u || (modifier & 0xFCFFFC3Fu) != 0u) {
        return 0u;
    }
    return 29u * 4u;
}

[[nodiscard]] constexpr u32 EmbeddedVsShaderPacketBytes(const u32* vs_regs) noexcept {
    if (vs_regs == nullptr || (vs_regs[1] & ~0xFFu) != 0u) {
        return 0u;
    }
    return 29u * 4u;
}

[[nodiscard]] constexpr u32 PsShaderPacketBytes(const u32* ps_regs, u32 packet_bytes) noexcept {
    if (ps_regs != nullptr && ps_regs[1] != 0u) {
        return 0u;
    }
    return packet_bytes;
}

[[nodiscard]] constexpr u32 EmbeddedPsShaderPacketBytes(const u32* ps_regs,
                                                        u32 packet_bytes) noexcept {
    if (ps_regs == nullptr || (ps_regs[1] & ~0xFFu) != 0u) {
        return 0u;
    }
    return packet_bytes;
}

[[nodiscard]] constexpr u32 LsShaderPacketBytes(const u32* ls_regs, u32 modifier) noexcept {
    if (ls_regs == nullptr || ls_regs[1] != 0u) {
        return 0u;
    }
    const u32 allowed = (modifier & 0xFFFFFC3Fu) == 0u ? 0xFFFFFC3Fu : 0xFCFFFC3Fu;
    return (modifier & allowed) == 0u ? (23u * 4u) : 0u;
}

[[nodiscard]] constexpr u32 EsShaderPacketBytes(const u32* es_regs, u32 modifier) noexcept {
    if (es_regs == nullptr || es_regs[1] != 0u || (modifier & 0xFCFFFC3Fu) != 0u) {
        return 0u;
    }
    return 20u * 4u;
}

[[nodiscard]] constexpr u32 GsShaderPacketBytes(const u32* gs_regs) noexcept {
    if (gs_regs == nullptr || gs_regs[1] != 0u) {
        return 0u;
    }
    return 29u * 4u;
}

[[nodiscard]] constexpr u32 HsShaderPacketBytes(const u32* hs_regs) noexcept {
    if (hs_regs == nullptr || hs_regs[1] != 0u) {
        return 0u;
    }
    return 30u * 4u;
}

/// `dcb.setUserDataRegion` reserves and emits `count + 4` dwords (2-dword hint NOP + SET_SH_REG).
[[nodiscard]] constexpr u32 UserDataRegionPacketBytes(u32 start_slot, u32 count,
                                                      const u32* values) noexcept {
    if (values == nullptr || count == 0u || start_slot >= 16u || start_slot + count > 16u) {
        return 0u;
    }
    return (4u + count) * 4u;
}

void ApplyHookWriteReg(HookDirectStateView& view, u32 word_idx, u32 val) noexcept;
void ApplyHookWriteRegRange(HookDirectStateView& view, u32 start_word, u32 num_words,
                            const u32* vals) noexcept;
void ApplyHookWriteUserData(HookDirectStateView& view, u32 sw_stage, u32 first_slot, u32 num_slots,
                            const u32* vals, u32 hook_id) noexcept;
void ApplyHookSetVsShader(HookDirectStateView& view, const u32* vs_words, u32 modifier,
                          bool update = false) noexcept;
void ApplyHookSetEmbeddedVsShader(HookDirectStateView& view, const u32* vs_words) noexcept;
void ApplyHookSetPsShader(HookDirectStateView& view, const u32* ps_words, bool is_sdk350,
                          bool update = false) noexcept;
void ApplyHookSetEmbeddedPsShader(HookDirectStateView& view, const u32* ps_words) noexcept;
void ApplyHookSetLsShader(HookDirectStateView& view, const u32* ls_words, u32 modifier) noexcept;
void ApplyHookSetEsShader(HookDirectStateView& view, const u32* es_words, u32 modifier) noexcept;
void ApplyHookSetGsShader(HookDirectStateView& view, const u32* gs_words,
                          bool update = false) noexcept;
void ApplyHookSetHsShader(HookDirectStateView& view, const u32* hs_words, u32 ls_hs_config,
                          bool update = false) noexcept;
void ApplyHookSetIndexBuffer(HookDirectStateView& view, u64 ib_addr) noexcept;
void ApplyHookSetIndexSize(HookDirectStateView& view, u32 idx_bytes) noexcept;
void ApplyHookSetNumInstances(HookDirectStateView& view, u32 inst_count) noexcept;
void ApplyHookSetViewport(HookDirectStateView& view, u32 vp_idx, u32 dmin_raw, u32 dmax_raw,
                          const u32* scale_words, const u32* offset_words) noexcept;
/// Returns packet_bytes (0 if variable/unknown SDK and caller should leave cursor for WalkTo).
[[nodiscard]] inline u32 RenderTargetPacketBytes(const u32* target, u32 sdk) noexcept {
    if (target == nullptr) {
        return 12u;
    }
    if (sdk != 0 && sdk < 0x04000000u) {
        return target[0] == 0 ? 12u : 60u;
    }
    return 0u;
}

u32 ApplyHookSetRenderTarget(HookDirectStateView& dst, u32 slot, const u32* target,
                             u32 sdk) noexcept;
u32 ApplyHookSetDepthRenderTarget(HookDirectStateView& dst, const u32* target) noexcept;
void ApplyHookClearState(HookDirectStateView& dst) noexcept;
void ApplyHookInitState(HookDirectStateView& dst, BbCp::GnmDirect::InitStateKind kind) noexcept;

/// Pure state-update primitives on `HookDirectStream` (used by both live hooks and unit tests).
void HookDirectWriteReg(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                        u32 packet_bytes, u32 reg_word, u32 value,
                        const DcbStream* ref_stream = nullptr, u32 hook_id = 0) noexcept;

void HookDirectWriteRegRange(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                             u32 packet_bytes, u32 first_word, u32 count, const u32* values,
                             const DcbStream* ref_stream = nullptr, u32 hook_id = 0) noexcept;

void HookDirectWriteUserData(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                             u32 packet_bytes, u32 stage, u32 start_slot, u32 count,
                             const u32* values, const DcbStream* ref_stream = nullptr,
                             u32 hook_id = 0) noexcept;

void HookDirectSetVsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* vs_regs, u32 modifier, bool update,
                           const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetEmbeddedVsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                                   const u32* vs_regs,
                                   const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetPsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* ps_regs, bool update, bool sdk350, u32 packet_bytes,
                           const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetEmbeddedPsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                                   const u32* ps_regs, u32 packet_bytes,
                                   const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetLsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* ls_regs, u32 modifier,
                           const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetEsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* es_regs, u32 modifier,
                           const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetHsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* hs_regs, u32 ls_hs_config, bool update,
                           const DcbStream* ref_stream = nullptr,
                           bool has_exact_config = false) noexcept;

void HookDirectSetGsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* gs_regs, bool update,
                           const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetIndexBuffer(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                              u64 index_addr, const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetIndexSize(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                            u32 index_size, const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetNumInstances(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                               u32 count, const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetViewport(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr, u32 vp_id,
                           u32 dmin_bits, u32 dmax_bits, const u32* scale, const u32* offset,
                           const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetRenderTarget(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                               u32 slot, const u32* target, u32 sdk,
                               const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetDepthRenderTarget(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                                    const u32* target,
                                    const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectSetPredication(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                              u32 pred_op, const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectClearState(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                          u32 packet_bytes, const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectInitState(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                         u32 packet_bytes, BbCp::GnmDirect::InitStateKind kind,
                         const DcbStream* ref_stream = nullptr, u32 hook_id = 0) noexcept;

void HookDirectAdvanceRaw(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                          u32 packet_bytes, const DcbStream* ref_stream = nullptr,
                          u32 hook_id = 0) noexcept;

void HookDirectNoteDraw(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr, u32 method,
                        u32 count, u64 index_addr, u32 packet_bytes,
                        const DcbStream* ref_stream = nullptr) noexcept;

void HookDirectNoteDrawInline(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                              u32 inline_nop_dwords, u32 count, u64 inline_ib_addr,
                              const DcbStream* ref_stream = nullptr) noexcept;

/// Verify mode: compares `hd` bit-for-bit against `ref_stream` (built by WalkTo) up to `cmdptr`.
/// Returns true if all compared registers, known bits, and versions match.
bool VerifyHookDirectAgainstStream(HookDirectStream& hd, const DcbStream& ref_stream, u64 beginptr,
                                   u64 endptr, u64 cmdptr, bool is_draw) noexcept;

/// Resets `hd` to match `ref_stream` when a stream is reset or created.
void ResetHookDirectFromStream(HookDirectStream& hd, const DcbStream& ref_stream, u64 beginptr,
                               u64 endptr, u64 cmdptr) noexcept;

// ---- Hook entry points called from bbport_gnm_dcb.cpp and gnm_commands.cpp ------------------

void ObserveHookSetReg(u64 dcb_ptr, u32 packet_bytes, u32 reg_word, u32 value,
                       u32 hook_id = 0) noexcept;
void ObserveHookSetRegPair(u64 dcb_ptr, u32 packet_bytes, u32 first_word, u32 v0, u32 v1,
                           u32 hook_id = 0) noexcept;
void ObserveHookSetBlendColor(u64 dcb_ptr, u32 r, u32 g, u32 b, u32 a) noexcept;
void ObserveHookSetUserData(u64 dcb_ptr, u32 packet_bytes, u32 stage, u32 start_slot, u32 count,
                            const u32* values, u32 hook_id = 0) noexcept;
void ObserveHookSetPointerInUserData(u64 dcb_ptr, u32 stage, u32 start_slot, u64 ptr) noexcept;
void ObserveHookSetVsShader(u64 dcb_ptr, const u32* vs_regs, u32 modifier, bool update) noexcept;
void ObserveHookSetEmbeddedVsShader(u64 dcb_ptr, const u32* vs_regs) noexcept;
void ObserveHookSetPsShader(u64 dcb_ptr, const u32* ps_regs, bool update, bool sdk350,
                            u32 packet_bytes) noexcept;
void ObserveHookSetEmbeddedPsShader(u64 dcb_ptr, const u32* ps_regs, u32 packet_bytes) noexcept;
void ObserveHookSetLsShader(u64 dcb_ptr, const u32* ls_regs, u32 modifier) noexcept;
void ObserveHookSetEsShader(u64 dcb_ptr, const u32* es_regs, u32 modifier) noexcept;
void ObserveHookSetHsShader(u64 dcb_ptr, const u32* hs_regs, u32 ls_hs_config,
                            bool update) noexcept;
void ObserveHookSetGsShader(u64 dcb_ptr, const u32* gs_regs, bool update) noexcept;
void ObserveHookSetIndexBuffer(u64 dcb_ptr, u64 index_addr) noexcept;
void ObserveHookSetIndexSize(u64 dcb_ptr, u32 index_size) noexcept;
void ObserveHookSetNumInstances(u64 dcb_ptr, u32 count) noexcept;
void ObserveHookSetViewport(u64 dcb_ptr, u32 vp_id, u32 dmin_bits, u32 dmax_bits, const u32* scale,
                            const u32* offset) noexcept;
void ObserveHookSetRenderTarget(u64 dcb_ptr, u32 slot, const u32* target, u32 sdk) noexcept;
void ObserveHookSetDepthRenderTarget(u64 dcb_ptr, const u32* target) noexcept;
void ObserveHookSetPredication(u64 dcb_ptr, u32 pred_op) noexcept;
void ObserveHookClearState(u64 dcb_ptr, u32 packet_bytes) noexcept;
void ObserveHookAdvanceRaw(u64 dcb_ptr, u32 packet_bytes, u32 hook_id = 0) noexcept;
void ObserveHookAllocate(u64 dcb_ptr, u32 bytes, u32 align_pow2) noexcept;

} // namespace Vulkan::GameVkDirect

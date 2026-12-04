// SPDX-License-Identifier: MPL-2.0
// Fast replace-mode handlers for covered libGnm DrawCommandBuffer, ConstantCommandBuffer, and
// DispatchCommandBuffer methods. Replaces guest libGnm bodies via Core::InstallFastGuestReplaceHook
// while preserving exact Gnm::CommandBuffer binary contracts (m_beginptr, m_endptr, m_cmdptr,
// m_callback overflow fallback) and 100% Zero-CP / PM4-fallback safety.
#pragma once

#include <cstdint>

#include "shim/fast_entry_hook.h"

namespace BbGnmDcbReplace {

enum class ReplaceMode : std::uint8_t {
    Off = 0,     ///< Disabled (BB_GNM_DCB_REPLACE=0): observe-only hooks.
    FastPm4 = 1, ///< Default (BB_GNM_DCB_REPLACE=1 | fast_pm4): inline flat PM4 emission + HookDirect update.
    State = 2,   ///< BB_GNM_DCB_REPLACE=state: replace state/shader/userdata/alloc/ccb only.
    Elide = 3,   ///< BB_GNM_DCB_REPLACE=elide | elide_pm4: emit 8B IT_NOP guard (or pure advance).
};

/// Magic payload word in word[1] of an 8-byte IT_NOP guard emitted in Elide mode.
inline constexpr std::uint32_t kReplacedPm4Magic = 0x6875BEEFu;

/// Runtime configuration (BB_GNM_DCB_REPLACE and BB_GNM_DCB_REPLACE_NOP_GUARD).
[[nodiscard]] ReplaceMode GetReplaceMode() noexcept;
void SetReplaceModeForTest(ReplaceMode mode) noexcept;
void ClearReplaceModeOverrideForTest() noexcept;

[[nodiscard]] bool NopGuardEnabled() noexcept;
void SetNopGuardForTest(bool enabled) noexcept;
void ClearNopGuardOverrideForTest() noexcept;

/// True when `name` should be installed with Core::InstallFastGuestReplaceHook under the active
/// BB_GNM_DCB_REPLACE mode and runtime prerequisites (HookDirect=On + ZeroCp=On, or non-elide
/// BB_GNM_HLE_DIRECT_REGS=1, with no verify mode).
[[nodiscard]] bool ShouldReplaceMethod(const char* name) noexcept;

/// Diagnostics & counters for A/B verification.
struct Stats {
    std::uint64_t replaced_calls = 0;
    std::uint64_t fallback_overflow_calls = 0;
    std::uint64_t fallback_unsupported_calls = 0;
    std::uint64_t pm4_bytes_emitted = 0;
    std::uint64_t pm4_bytes_elided = 0;
};

[[nodiscard]] Stats GetStats() noexcept;
void ResetStatsForTest() noexcept;
void Report() noexcept;

/// Low-level Gnm::CommandBuffer binary contract helpers (exposed for unit tests).
[[nodiscard]] bool ReserveCommandSpace(std::uint64_t cb_ptr, std::uint32_t reserve_bytes,
                                       std::uint64_t& out_begin, std::uint64_t& out_end,
                                       std::uint64_t& out_cmd) noexcept;
void CommitCommandPtr(std::uint64_t cb_ptr, std::uint64_t new_cmdptr) noexcept;
void WriteNopGuard(std::uint64_t cmdptr, std::uint32_t packet_bytes,
                   std::uint32_t magic = kReplacedPm4Magic) noexcept;

// ---- FastEntryReplacer entrypoints wired into BbGnmLib::Implementation::replace_fast ----------

// Graphics draws (skipped in ReplaceMode::State)
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceDrawIndexFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceDrawIndexAutoFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceDrawIndexOffsetFast(std::uint64_t tag, const Core::FastEntryArgs* a);

// CommandBuffer allocators
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAllocateFast(std::uint64_t tag, const Core::FastEntryArgs* a);

// Graphics state & register setters
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetRenderTargetMaskFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetBlendControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetBlendColorFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetStencilFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetDepthStencilControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetRenderTargetFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetDepthRenderTargetFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPrimitiveTypeFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetIndexSizeFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetIndexBufferFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetVgtControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetActiveShaderStagesFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetViewportFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetScreenScissorFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetDbRenderControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetClipControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPrimitiveSetupFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetScanModeControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetCbControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetStencilOpControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetDepthStencilDisableFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetDepthBoundsRangeFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetIndexOffsetFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetNumInstancesFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetVertexQuantizationFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetViewportTransformControlFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetLineWidthFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetClampFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetZFormatFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetFrontFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetBackFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetVertexReuseEnableFast(std::uint64_t tag, const Core::FastEntryArgs* a);

// Graphics user-data & sharps
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetVsharpFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetTsharpFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetSsharpFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetVsharpGfx4Fast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetTsharpGfx4Fast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetSsharpGfx4Fast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPointerFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetUserDataFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetUserDataRegionFast(std::uint64_t tag, const Core::FastEntryArgs* a);

// Graphics shaders
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPsShaderUsageFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetPsShader350Fast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceUpdatePsShader350Fast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetVsShaderFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceUpdateVsShaderFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetEsShaderFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceSetLsShaderFast(std::uint64_t tag, const Core::FastEntryArgs* a);

// ConstantCommandBuffer (`ccb.*`)
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceCcbIncrementCeFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceCcbIncrementCeDispatchDrawFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceCcbWaitOnDeCounterDiffFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceCcbDumpConstRamFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceCcbWriteConstRamFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceCcbAllocateCpRamWriteFast(std::uint64_t tag, const Core::FastEntryArgs* a);

// DispatchCommandBuffer (`dispatch.*`) user-data
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAcbSetVsharpFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAcbSetTsharpFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAcbSetSsharpFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAcbSetPointerFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAcbSetUserDataFast(std::uint64_t tag, const Core::FastEntryArgs* a);
Core::FastReplaceOutcome __attribute__((sysv_abi))
ReplaceAcbSetUserDataRegionFast(std::uint64_t tag, const Core::FastEntryArgs* a);

} // namespace BbGnmDcbReplace

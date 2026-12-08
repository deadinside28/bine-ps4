// SPDX-License-Identifier: MPL-2.0
// Fast replace-mode handlers for covered libGnm DrawCommandBuffer, ConstantCommandBuffer, and
// DispatchCommandBuffer methods.
#include "gnm_lib/bbport_gnm_dcb_replace.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>

#include "cp/cp_pm4.h"
#include "cp/zero_cp_assembler.h"
#include "cp/zero_cp_records.h"
#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_consts.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/gnm_hle_direct_state.h"
#include "platform/ps4_core_api.h"
#include "render/v2_ready_hook_traps.h"
#include "shim/bb_env.h"
#include "shim/gnm_state.h"

namespace BbGnmDcbReplace {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Outcome = Core::FastReplaceOutcome;

constexpr u32 kSdk400 = 0x04008061u;
constexpr u32 kHintNopMagic = 0x68750000u;

std::atomic<int> g_mode_override{-1};
std::atomic<int> g_nop_guard_override{-1};

std::atomic<u64> g_replaced_calls{0};
std::atomic<u64> g_fallback_overflow_calls{0};
std::atomic<u64> g_fallback_unsupported_calls{0};
std::atomic<u64> g_pm4_bytes_emitted{0};
std::atomic<u64> g_pm4_bytes_elided{0};

constexpr u32 kReplaceStatSlots = 64u;

struct alignas(64) ReplaceStatSlot {
    std::atomic<bool> in_use{false};
    std::atomic<u64> replaced_calls{0};
    std::atomic<u64> pm4_bytes_emitted{0};
    std::atomic<u64> pm4_bytes_elided{0};
};

std::array<std::atomic<ReplaceStatSlot*>, kReplaceStatSlots> g_replace_stat_pool{};
std::atomic<u32> g_replace_stat_bound{0};
constinit thread_local ReplaceStatSlot* tls_replace_stat_slot = nullptr;

[[nodiscard]] inline bool ReplaceTicketOptEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GNM_LIB_TICKET_OPT");
    return enabled;
}

constinit thread_local bool tls_replace_stat_slot_destroyed = false;

[[gnu::noinline]] ReplaceStatSlot* AcquireReplaceStatSlotSlow() noexcept {
    if (tls_replace_stat_slot_destroyed) [[unlikely]] {
        return nullptr;
    }
    struct SlotExitGuard {
        ReplaceStatSlot* slot = nullptr;
        ~SlotExitGuard() {
            tls_replace_stat_slot_destroyed = true;
            if (slot != nullptr) {
                const u64 calls = slot->replaced_calls.load(std::memory_order_relaxed);
                const u64 emitted = slot->pm4_bytes_emitted.load(std::memory_order_relaxed);
                const u64 elided = slot->pm4_bytes_elided.load(std::memory_order_relaxed);
                if (calls != 0) {
                    g_replaced_calls.fetch_add(calls, std::memory_order_relaxed);
                    slot->replaced_calls.store(0, std::memory_order_relaxed);
                }
                if (emitted != 0) {
                    g_pm4_bytes_emitted.fetch_add(emitted, std::memory_order_relaxed);
                    slot->pm4_bytes_emitted.store(0, std::memory_order_relaxed);
                }
                if (elided != 0) {
                    g_pm4_bytes_elided.fetch_add(elided, std::memory_order_relaxed);
                    slot->pm4_bytes_elided.store(0, std::memory_order_relaxed);
                }
                tls_replace_stat_slot = nullptr;
                slot->in_use.store(false, std::memory_order_release);
                slot = nullptr;
            }
        }
    };
    thread_local SlotExitGuard guard;
    for (u32 i = 0; i < kReplaceStatSlots; ++i) {
        ReplaceStatSlot* slot = g_replace_stat_pool[i].load(std::memory_order_acquire);
        if (slot == nullptr) {
            auto* fresh = new ReplaceStatSlot{};
            fresh->in_use.store(true, std::memory_order_relaxed);
            ReplaceStatSlot* expected = nullptr;
            if (g_replace_stat_pool[i].compare_exchange_strong(
                    expected, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
                u32 prev = g_replace_stat_bound.load(std::memory_order_relaxed);
                while (prev < i + 1u &&
                       !g_replace_stat_bound.compare_exchange_weak(
                           prev, i + 1u, std::memory_order_release, std::memory_order_relaxed)) {
                }
                tls_replace_stat_slot = fresh;
                guard.slot = fresh;
                return fresh;
            }
            delete fresh;
            slot = expected;
        }
        if (!slot->in_use.exchange(true, std::memory_order_acq_rel)) {
            tls_replace_stat_slot = slot;
            guard.slot = slot;
            return slot;
        }
    }
    return nullptr;
}

std::atomic<int> g_replace_stats_override{-1};

[[nodiscard]] inline bool ReplaceStatsEnabled() noexcept {
    const int ov = g_replace_stats_override.load(std::memory_order_relaxed);
    if (ov >= 0) [[unlikely]] {
        return ov != 0;
    }
    static const bool on =
        bb_env_on("BB_GAME_VK_DIRECT_REPORT") || bb_env_on("BB_GNM_DCB_REPLACE_STATS");
    return on;
}

inline void AddReplaceStats(u64 calls, u64 emitted_bytes, u64 elided_bytes) noexcept {
    if (!ReplaceStatsEnabled()) [[likely]] {
        return;
    }
    if (ReplaceTicketOptEnabled()) {
        ReplaceStatSlot* slot = tls_replace_stat_slot;
        if (slot == nullptr) [[unlikely]] {
            slot = AcquireReplaceStatSlotSlow();
        }
        if (slot != nullptr) [[likely]] {
            if (calls != 0) {
                slot->replaced_calls.store(
                    slot->replaced_calls.load(std::memory_order_relaxed) + calls,
                    std::memory_order_relaxed);
            }
            if (emitted_bytes != 0) {
                slot->pm4_bytes_emitted.store(
                    slot->pm4_bytes_emitted.load(std::memory_order_relaxed) + emitted_bytes,
                    std::memory_order_relaxed);
            }
            if (elided_bytes != 0) {
                slot->pm4_bytes_elided.store(
                    slot->pm4_bytes_elided.load(std::memory_order_relaxed) + elided_bytes,
                    std::memory_order_relaxed);
            }
            return;
        }
    }
    if (calls != 0) {
        g_replaced_calls.fetch_add(calls, std::memory_order_relaxed);
    }
    if (emitted_bytes != 0) {
        g_pm4_bytes_emitted.fetch_add(emitted_bytes, std::memory_order_relaxed);
    }
    if (elided_bytes != 0) {
        g_pm4_bytes_elided.fetch_add(elided_bytes, std::memory_order_relaxed);
    }
}

[[nodiscard]] ReplaceMode ParseReplaceEnvMode() noexcept {
    const char* v = bb_env("BB_GNM_DCB_REPLACE");
    if (v == nullptr || v[0] == '\0') {
        return ReplaceMode::FastPm4;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return ReplaceMode::Off;
    }
    if (std::strcmp(v, "state") == 0 || std::strcmp(v, "STATE") == 0) {
        return ReplaceMode::State;
    }
    if (std::strcmp(v, "elide") == 0 || std::strcmp(v, "ELIDE") == 0 ||
        std::strcmp(v, "elide_pm4") == 0 || std::strcmp(v, "ELIDE_PM4") == 0) {
        return ReplaceMode::Elide;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "fast_pm4") == 0 || std::strcmp(v, "FAST_PM4") == 0 ||
        std::strcmp(v, "true") == 0) {
        return ReplaceMode::FastPm4;
    }
    return ReplaceMode::Off;
}

[[nodiscard]] constexpr Outcome RunOriginal() noexcept {
    return Outcome{0u, 0u};
}

[[nodiscard]] constexpr Outcome Replaced(u64 ret_rax = 0u) noexcept {
    return Outcome{ret_rax, 1u};
}

[[nodiscard]] inline u32 FastXmmU32(const Core::FastEntryArgs* a, u32 idx) noexcept {
    u32 v = 0;
    // InstallFastGuestReplaceHook keeps xmm0..xmm7 (16 bytes each) directly below FastEntryArgs.
    const auto* base = reinterpret_cast<const u8*>(a) - 8 * 16;
    std::memcpy(&v, base + idx * 16, sizeof(v));
    return v;
}

[[nodiscard]] constexpr u32 MakeType3(BbCp::Op op, u32 body_words, bool compute = false) noexcept {
    return 0xC0000000u | ((body_words - 1u) << 16) | (static_cast<u32>(op) << 8) |
           (compute ? 2u : 0u);
}

inline void PadWithNop(u32* dst, u32 emitted_dwords, u32 total_dwords,
                       u32 magic = kHintNopMagic) noexcept {
    if (emitted_dwords >= total_dwords) {
        return;
    }
    const u32 rem = total_dwords - emitted_dwords;
    if (rem == 1u) {
        dst[emitted_dwords] = 0x80000000u; // Type-2 single-dword filler NOP
        return;
    }
    dst[emitted_dwords] = 0xC0001000u | ((rem - 2u) << 16);
    dst[emitted_dwords + 1u] = magic;
}

inline u32 EmitSetContextReg1(u32* dst, u32 reg_word, u32 val) noexcept {
    dst[0] = MakeType3(BbCp::Op::SetContextReg, 2u);
    dst[1] = reg_word - BbCp::Bank::Context;
    dst[2] = val;
    return 3u;
}

inline u32 EmitSetContextRegN(u32* dst, u32 reg_word, u32 count, const u32* vals) noexcept {
    dst[0] = MakeType3(BbCp::Op::SetContextReg, 1u + count);
    dst[1] = reg_word - BbCp::Bank::Context;
    std::memcpy(dst + 2u, vals, count * sizeof(u32));
    return 2u + count;
}

inline u32 EmitSetUconfigReg1(u32* dst, u32 reg_word, u32 val) noexcept {
    dst[0] = MakeType3(BbCp::Op::SetUconfigReg, 2u);
    dst[1] = reg_word - BbCp::Bank::Uconfig;
    dst[2] = val;
    return 3u;
}

inline u32 EmitSetShRegN(u32* dst, u32 reg_word, u32 count, const u32* vals,
                         bool compute = false) noexcept {
    dst[0] = MakeType3(BbCp::Op::SetShReg, 1u + count, compute);
    dst[1] = reg_word - BbCp::Bank::Sh;
    std::memcpy(dst + 2u, vals, count * sizeof(u32));
    return 2u + count;
}

[[nodiscard]] constexpr u32 StageUserDataBase(u32 stage) noexcept {
    if (stage == 0u) {
        return 0x2E40u; // COMPUTE_USER_DATA_0
    }
    if (stage <= 6u) {
        return 0x2C0Cu + (stage - 1u) * 0x40u;
    }
    return 0u;
}

inline void NoteLibTicket(u64 cmdptr) noexcept {
    if (cmdptr != 0u && BbGnmReady::LibTicketsNeeded()) [[unlikely]] {
        BbGnmReady::NoteLibSetReg(cmdptr);
        BbGnmShadow::NoteLibSetReg(cmdptr);
    }
}

inline void NoteReplaced(u32 packet_bytes, bool elided) noexcept {
    if (elided) {
        const u64 guard_bytes = (NopGuardEnabled() && packet_bytes >= 8u) ? 8u : 0u;
        AddReplaceStats(1u, guard_bytes, packet_bytes);
    } else {
        AddReplaceStats(1u, packet_bytes, 0u);
    }
}

inline void NoteOverflowFallback() noexcept {
    g_fallback_overflow_calls.fetch_add(1, std::memory_order_relaxed);
}

inline void NoteUnsupportedFallback() noexcept {
    g_fallback_unsupported_calls.fetch_add(1, std::memory_order_relaxed);
}

inline bool IsElideMode() noexcept {
    return GetReplaceMode() == ReplaceMode::Elide;
}

[[nodiscard]] inline bool HookDirectEnabledFast(const BineGameVkDirectOps* gvk) noexcept {
    if (!gvk) {
        return false;
    }
    if (gvk->hook_direct_enabled_ptr != nullptr) [[likely]] {
        return *gvk->hook_direct_enabled_ptr != 0;
    }
    return gvk->hook_direct_enabled != nullptr && gvk->hook_direct_enabled() != 0;
}

[[nodiscard]] inline bool GameVkEnabledFast(const BineGameVkDirectOps* gvk) noexcept {
    if (!gvk) {
        return false;
    }
    if (gvk->enabled_ptr != nullptr) [[likely]] {
        return *gvk->enabled_ptr != 0;
    }
    return gvk->enabled != nullptr && gvk->enabled() != 0;
}

[[nodiscard]] inline bool ShouldNotifyHookDirectPerCall(const BineGameVkDirectOps* gvk) noexcept {
    if (!HookDirectEnabledFast(gvk)) {
        return false;
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled() && gvk->hook_direct_on &&
        gvk->hook_direct_on() != 0) [[unlikely]] {
        return false;
    }
    return true;
}

inline Outcome ReplaceSingleContextReg(u64 dcb, u32 reg_word, u32 val, u32 hook_id) noexcept {
    constexpr u32 kBytes = 12u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(dcb, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(dcb, reg_word, val, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_reg(dcb, kBytes, reg_word, val, hook_id);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        EmitSetContextReg1(reinterpret_cast<u32*>(cmdptr), reg_word, val);
    }
    CommitCommandPtr(dcb, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

inline Outcome ReplacePairContextReg(u64 dcb, u32 reg_word, u32 v0, u32 v1, u32 hook_id) noexcept {
    constexpr u32 kBytes = 16u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(dcb, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (reg_word == 0xA00Cu) {
            BbGnmHle::GnmHleDirectState::OnSetScreenScissorPacked(dcb, v0, v1, kBytes);
        } else {
            BbGnmHle::GnmHleDirectState::OnSetContextRegPair(dcb, reg_word, v0, v1, kBytes);
        }
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_reg_pair(dcb, kBytes, reg_word, v0, v1, hook_id);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        const u32 pair[2] = {v0, v1};
        EmitSetContextRegN(reinterpret_cast<u32*>(cmdptr), reg_word, 2u, pair);
    }
    CommitCommandPtr(dcb, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

inline Outcome ReplaceUserDataBlock(u64 cb, u32 stage, u32 start_slot, u32 count, const u32* values,
                                    bool with_hint_nop, bool compute_hdr, u32 hook_id) noexcept {
    if (values == nullptr || count == 0u || start_slot >= 16u || start_slot + count > 16u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const u32 base_reg = StageUserDataBase(stage);
    if (base_reg == 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const u32 total_dwords = (with_hint_nop ? 4u : 2u) + count;
    const u32 kBytes = total_dwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(cb, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(cb, stage, start_slot, values, count,
                                                         kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_user_data(cb, kBytes, stage, start_slot, count, values, hook_id);
    }
    NoteLibTicket(cmdptr);
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        u32 off = 0u;
        if (with_hint_nop) {
            dst[0] = 0xC0001000u; // 2-dword hint NOP matching libSceGnm layout
            dst[1] = kHintNopMagic;
            off = 2u;
        }
        EmitSetShRegN(dst + off, base_reg + start_slot, count, values, compute_hdr);
    }
    CommitCommandPtr(cb, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

inline Outcome ReplaceVsShaderCommon(u64 dcb, const u32* vs_regs, u32 modifier,
                                     bool update) noexcept {
    if (vs_regs == nullptr || vs_regs[1] != 0u || (modifier & 0xFCFFFC3Fu) != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kDwords = 29u;
    constexpr u32 kBytes = kDwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(dcb, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetVsShader(dcb, vs_regs, modifier, update, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_vs_shader(dcb, vs_regs, modifier, update);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        const u32 rsrc1 = modifier == 0u ? vs_regs[2] : ((vs_regs[2] & 0xFCFFFC3Fu) | modifier);
        const u32 sh[4] = {vs_regs[0], 0u, rsrc1, vs_regs[3]};
        u32 off = EmitSetShRegN(dst, 0x2C48u, 4u, sh);
        if (!update) {
            off += EmitSetContextReg1(dst + off, 0xA207u, vs_regs[6]); // PA_CL_VS_OUT_CNTL
            off += EmitSetContextReg1(dst + off, 0xA1B1u, vs_regs[4]); // SPI_VS_OUT_CONFIG
            off += EmitSetContextReg1(dst + off, 0xA1C3u, vs_regs[5]); // SPI_SHADER_POS_FORMAT
        }
        PadWithNop(dst, off, kDwords);
    }
    CommitCommandPtr(dcb, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

inline Outcome ReplacePsShader350Common(u64 tag, u64 dcb, const u32* ps_regs,
                                        bool update) noexcept {
    if (ps_regs != nullptr && ps_regs[1] != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kDwords = 40u;
    constexpr u32 kBytes = kDwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(dcb, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPsShader(dcb, ps_regs, update, sdk350, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_ps_shader(dcb, ps_regs, update, sdk350, kBytes);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        u32 off = 0u;
        if (ps_regs == nullptr) {
            const u32 zeros[2] = {0u, 0u};
            off += EmitSetShRegN(dst + off, 0x2C08u, 2u, zeros);
            if (!update) {
                off += EmitSetContextReg1(dst + off, 0xA203u, 0u);
            }
            if (sdk350) {
                off += EmitSetContextReg1(dst + off, 0xA08Fu, 0xFu);
            }
        } else {
            const u32 sh[4] = {ps_regs[0], 0u, ps_regs[2], ps_regs[3]};
            off += EmitSetShRegN(dst + off, 0x2C08u, 4u, sh);
            if (!update) {
                off += EmitSetContextRegN(dst + off, 0xA1C4u, 2u, &ps_regs[4]);
                off += EmitSetContextRegN(dst + off, 0xA1B3u, 2u, &ps_regs[6]);
                off += EmitSetContextReg1(dst + off, 0xA1B6u, ps_regs[8]);
                off += EmitSetContextReg1(dst + off, 0xA1B8u, ps_regs[9]);
                off += EmitSetContextReg1(dst + off, 0xA203u, ps_regs[10]);
                off += EmitSetContextReg1(dst + off, 0xA08Fu, ps_regs[11]);
            }
        }
        PadWithNop(dst, off, kDwords);
    }
    CommitCommandPtr(dcb, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

} // namespace

ReplaceMode GetReplaceMode() noexcept {
    const int ov = g_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return static_cast<ReplaceMode>(ov);
    }
    static const ReplaceMode mode = ParseReplaceEnvMode();
    return mode;
}

void SetReplaceModeForTest(ReplaceMode mode) noexcept {
    g_mode_override.store(static_cast<int>(mode), std::memory_order_relaxed);
}

void ClearReplaceModeOverrideForTest() noexcept {
    g_mode_override.store(-1, std::memory_order_relaxed);
}

bool NopGuardEnabled() noexcept {
    const int ov = g_nop_guard_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool enabled = !bb_env_off("BB_GNM_DCB_REPLACE_NOP_GUARD");
    return enabled;
}

void SetNopGuardForTest(bool enabled) noexcept {
    g_nop_guard_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void ClearNopGuardOverrideForTest() noexcept {
    g_nop_guard_override.store(-1, std::memory_order_relaxed);
}

bool ShouldReplaceMethod(const char* name) noexcept {
    if (name == nullptr) {
        return false;
    }
    const ReplaceMode mode = GetReplaceMode();
    if (mode == ReplaceMode::Off) {
        return false;
    }
    // prepareFlip is patched in-place by the runtime driver on submit: never replace.
    if (std::strncmp(name, "dcb.prepareFlip", 15) == 0) {
        return false;
    }
    // In production mode (no test override), require HookDirect=On + ZeroCp=On (or non-elide
    // BB_GNM_HLE_DIRECT_REGS=1, which emits valid PM4 into the guest DCB) and no verify mode.
    if (g_mode_override.load(std::memory_order_relaxed) < 0) {
        if (BbGnmLib::VerifyEnabled()) {
            return false;
        }
        const bool hle_direct_pm4 =
            mode != ReplaceMode::Elide && BbGnmHle::GnmHleDirectRegsEnabled();
        if (!hle_direct_pm4) {
            if (!BbCp::ZeroCp::AssemblerSwitchOn()) {
                return false;
            }
            const auto* gvk = BinePs4::GameVk();
            if (!gvk || !gvk->hook_direct_on || gvk->hook_direct_on() == 0) {
                return false;
            }
        }
    }
    if (mode == ReplaceMode::State) {
        if (std::strncmp(name, "dcb.draw", 8) == 0 ||
            std::strncmp(name, "dcb.dispatch", 12) == 0 ||
            std::strcmp(name, "dcb.writeAtEndOfPipe") == 0 ||
            std::strcmp(name, "dcb.waitOnAddress") == 0 ||
            std::strcmp(name, "dcb.dmaData") == 0 ||
            std::strcmp(name, "dcb.triggerEvent") == 0) {
            return false;
        }
    }
    return true;
}

Stats GetStats() noexcept {
    u64 replaced = g_replaced_calls.load(std::memory_order_relaxed);
    u64 emitted = g_pm4_bytes_emitted.load(std::memory_order_relaxed);
    u64 elided = g_pm4_bytes_elided.load(std::memory_order_relaxed);
    const u32 bound = g_replace_stat_bound.load(std::memory_order_acquire);
    for (u32 i = 0; i < bound; ++i) {
        if (const ReplaceStatSlot* slot = g_replace_stat_pool[i].load(std::memory_order_acquire)) {
            replaced += slot->replaced_calls.load(std::memory_order_relaxed);
            emitted += slot->pm4_bytes_emitted.load(std::memory_order_relaxed);
            elided += slot->pm4_bytes_elided.load(std::memory_order_relaxed);
        }
    }
    return Stats{
        .replaced_calls = replaced,
        .fallback_overflow_calls = g_fallback_overflow_calls.load(std::memory_order_relaxed),
        .fallback_unsupported_calls = g_fallback_unsupported_calls.load(std::memory_order_relaxed),
        .pm4_bytes_emitted = emitted,
        .pm4_bytes_elided = elided,
    };
}

void ResetStatsForTest() noexcept {
    g_replace_stats_override.store(1, std::memory_order_relaxed);
    const u32 bound = g_replace_stat_bound.load(std::memory_order_acquire);
    for (u32 i = 0; i < bound; ++i) {
        if (ReplaceStatSlot* slot = g_replace_stat_pool[i].load(std::memory_order_acquire)) {
            slot->replaced_calls.store(0, std::memory_order_relaxed);
            slot->pm4_bytes_emitted.store(0, std::memory_order_relaxed);
            slot->pm4_bytes_elided.store(0, std::memory_order_relaxed);
        }
    }
    g_replaced_calls.store(0, std::memory_order_relaxed);
    g_fallback_overflow_calls.store(0, std::memory_order_relaxed);
    g_fallback_unsupported_calls.store(0, std::memory_order_relaxed);
    g_pm4_bytes_emitted.store(0, std::memory_order_relaxed);
    g_pm4_bytes_elided.store(0, std::memory_order_relaxed);
}

void Report() noexcept {
    const Stats s = GetStats();
    if (s.replaced_calls == 0 && s.fallback_overflow_calls == 0 &&
        s.fallback_unsupported_calls == 0) {
        return;
    }
    std::printf("gnm dcb replace: %llu replaced, %llu overflow-fallback, %llu unsupported-fallback, "
                "%llu B emitted, %llu B elided\n",
                static_cast<unsigned long long>(s.replaced_calls),
                static_cast<unsigned long long>(s.fallback_overflow_calls),
                static_cast<unsigned long long>(s.fallback_unsupported_calls),
                static_cast<unsigned long long>(s.pm4_bytes_emitted),
                static_cast<unsigned long long>(s.pm4_bytes_elided));
}

bool ReserveCommandSpace(u64 cb_ptr, u32 reserve_bytes, u64& out_begin, u64& out_end,
                         u64& out_cmd) noexcept {
    out_begin = 0;
    out_end = 0;
    out_cmd = 0;
    if (cb_ptr == 0u || (cb_ptr & 0x7u) != 0u || reserve_bytes == 0u || (reserve_bytes & 3u) != 0u) {
        return false;
    }
    std::memcpy(&out_begin, reinterpret_cast<const void*>(cb_ptr + 0x00), sizeof(u64));
    std::memcpy(&out_end, reinterpret_cast<const void*>(cb_ptr + 0x08), sizeof(u64));
    std::memcpy(&out_cmd, reinterpret_cast<const void*>(cb_ptr + 0x10), sizeof(u64));
    if (out_cmd == 0u || (out_cmd & 0x3u) != 0u || out_end < out_cmd) {
        return false;
    }
    return (out_end - out_cmd) >= static_cast<u64>(reserve_bytes);
}

void CommitCommandPtr(u64 cb_ptr, u64 new_cmdptr) noexcept {
    std::memcpy(reinterpret_cast<void*>(cb_ptr + 0x10), &new_cmdptr, sizeof(u64));
}

void WriteNopGuard(u64 cmdptr, u32 packet_bytes, u32 magic) noexcept {
    if (cmdptr == 0u || packet_bytes < 8u || (packet_bytes & 3u) != 0u) {
        return;
    }
    const u32 dwords = packet_bytes >> 2;
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = 0xC0001000u | ((dwords - 2u) << 16);
    pkt[1] = magic;
}

// ---- Graphics Draws ---------------------------------------------------------------------------

Outcome __attribute__((sysv_abi)) ReplaceDrawIndexFast(u64, const Core::FastEntryArgs* a) {
    // Only replace unmodified direct drawIndex (drawModifier == 0); predicated/modified draws
    // fall through to original libGnm so any SDK-specific initiator bits stay exact.
    if (u32(a->rcx) != 0u || a->rdx == 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kBytes = 24u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 index_count = u32(a->rsi);
    const u64 index_addr = a->rdx;
    const auto* gvk = BinePs4::GameVk();
    if (gvk && gvk->enabled && gvk->enabled() != 0) {
        gvk->observe_dcb_draw(a->rdi, 0u /*kDrawIndex*/, beginptr, endptr, cmdptr, index_addr,
                              index_count, 0u);
    }
    if (index_addr != 0u) {
        BbGnmObjects::PublishTransientBuffer(index_addr & ~1ull, 0u);
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::DrawIndex2, 5u);
    pkt[1] = index_count;
    pkt[2] = static_cast<u32>(index_addr);
    pkt[3] = static_cast<u32>(index_addr >> 32) & 0xFFu;
    pkt[4] = index_count;
    pkt[5] = 0u; // DI_SRC_SEL_DMA
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceDrawIndexAutoFast(u64, const Core::FastEntryArgs* a) {
    if (u32(a->rdx) != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kBytes = 12u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 index_count = u32(a->rsi);
    const auto* gvk = BinePs4::GameVk();
    if (gvk && gvk->enabled && gvk->enabled() != 0) {
        gvk->observe_dcb_draw(a->rdi, 1u /*kDrawIndexAuto*/, beginptr, endptr, cmdptr, 0u,
                              index_count, 0u);
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::DrawIndexAuto, 2u);
    pkt[1] = index_count;
    pkt[2] = 2u; // DI_SRC_SEL_AUTO_INDEX
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceDrawIndexOffsetFast(u64, const Core::FastEntryArgs* a) {
    if (u32(a->rcx) != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kBytes = 20u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 index_offset = u32(a->rsi);
    const u32 index_count = u32(a->rdx);
    const auto* gvk = BinePs4::GameVk();
    if (gvk && gvk->enabled && gvk->enabled() != 0) {
        gvk->observe_dcb_draw(a->rdi, 2u /*kDrawIndexOffset*/, beginptr, endptr, cmdptr, 0u,
                              index_count, index_offset);
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::DrawIndexOffset2, 4u);
    pkt[1] = index_offset + index_count;
    pkt[2] = index_offset;
    pkt[3] = index_count;
    pkt[4] = 0u; // DI_SRC_SEL_DMA
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

// ---- CommandBuffer Allocator ------------------------------------------------------------------

Outcome __attribute__((sysv_abi)) ReplaceAllocateFast(u64, const Core::FastEntryArgs* a) {
    const u64 cb_ptr = a->rdi;
    const u32 bytes = u32(a->rsi);
    const u32 align_pow2 = u32(a->rdx);
    if (cb_ptr == 0u || (cb_ptr & 0x7u) != 0u || bytes == 0u || align_pow2 >= 24u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    u64 endptr = 0;
    u64 cmdptr = 0;
    std::memcpy(&endptr, reinterpret_cast<const void*>(cb_ptr + 0x08), sizeof(u64));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(cb_ptr + 0x10), sizeof(u64));
    if (cmdptr == 0u || (cmdptr & 0x3u) != 0u || endptr <= cmdptr) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u64 align = u64(1) << align_pow2;
    const u64 slice = (cmdptr + 8ull + align - 1ull) & ~(align - 1ull);
    const u64 new_cmdptr = (slice + static_cast<u64>(bytes) + 3ull) & ~3ull;
    if (new_cmdptr <= cmdptr || new_cmdptr > endptr) {
        // Buffer full: must delegate to original libGnm so guest m_callback allocates a new chunk.
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u64 total_bytes = new_cmdptr - cmdptr;
    const u32 total_dwords = static_cast<u32>(total_bytes >> 2);
    if (total_dwords < 2u || total_dwords > 0x3FFFu) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(cb_ptr, static_cast<u32>(total_bytes));
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_allocate(cb_ptr, bytes, align_pow2);
    }
    if (BbGnmAdmitContracts::Enabled()) {
        BbGnmAdmitContracts::NoteCbAllocSlice(slice, bytes);
    }
    if (BbGnmObjects::Enabled()) {
        BbGnmObjects::PublishTransientBuffer(slice, bytes);
    }
    if (BbGnmConsts::SliceTracking()) {
        BbGnmConsts::NoteSlice(slice, bytes, BbGnmConsts::Origin::CbAlloc);
    }
    // Always write the 8-byte PM4 IT_NOP header wrapping the guest-filled payload slice.
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = 0xC0001000u | ((total_dwords - 2u) << 16);
    pkt[1] = kHintNopMagic;
    CommitCommandPtr(cb_ptr, new_cmdptr);
    AddReplaceStats(1u, 8u, 0u);
    return Replaced(slice);
}

// ---- Graphics State & Register Setters --------------------------------------------------------

Outcome __attribute__((sysv_abi)) ReplaceSetRenderTargetMaskFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA08Eu, u32(a->rsi), 0x1072FD0u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetBlendControlFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA1E0u + (u32(a->rsi) & 7u),
                                   u32(a->rdx) & 0xFFFF1FFFu, 0x1073090u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetBlendColorFast(u64, const Core::FastEntryArgs* a) {
    constexpr u32 kBytes = 24u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 c[4] = {FastXmmU32(a, 0), FastXmmU32(a, 1), FastXmmU32(a, 2), FastXmmU32(a, 3)};
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegRange(a->rdi, 0xA105u, c, 4u, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_blend_color(a->rdi, c[0], c[1], c[2], c[3]);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        EmitSetContextRegN(reinterpret_cast<u32*>(cmdptr), 0xA105u, 4u, c);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetStencilFast(u64, const Core::FastEntryArgs* a) {
    const u32 v = u32(a->rsi);
    return ReplacePairContextReg(a->rdi, 0xA10Cu, v, v, 0x1073190u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetDepthStencilControlFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA200u, u32(a->rsi) & 0xC07007FFu, 0x1073250u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetRenderTargetFast(u64 tag, const Core::FastEntryArgs* a) {
    const u32 slot = u32(a->rsi);
    const auto* target = reinterpret_cast<const u32*>(a->rdx);
    const u32 sdk = BbGnmLib::MatchedSdk(tag);
    if (slot >= 8u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    u32 kBytes = 0u;
    if (target == nullptr) {
        kBytes = 12u;
    } else if (sdk != 0u && sdk < 0x04000000u) {
        kBytes = (target[0] == 0u) ? 12u : 60u;
    } else {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    static thread_local uint32_t s_rt_env_epoch = ~0u;
    static thread_local bool s_skip_noop_rt_close = true;
    if (const uint32_t ep = bb_env_cache_epoch(); ep != s_rt_env_epoch) {
        s_rt_env_epoch = ep;
        s_skip_noop_rt_close = !bb_env_off("BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE");
    }
    const auto* gvk = BinePs4::GameVk();
    const bool defer_close = s_skip_noop_rt_close && HookDirectEnabledFast(gvk) &&
                             gvk->hook_direct_on && gvk->hook_direct_on() != 0;
    if (GameVkEnabledFast(gvk) && !defer_close) {
        gvk->close_dcb_span(a->rdi, 0u, 0u);
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetRenderTarget(a->rdi, slot, target, sdk, kBytes);
    }
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_render_target(a->rdi, slot, target, sdk);
    }
    if (target != nullptr && target[0] != 0u) {
        const u64 addr = u64(target[0]) << 8;
        const u32 extent = target[6];
        BbGnmObjects::PublishTargetTexture(addr, extent & 0xFFFFu, extent >> 16);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        constexpr u32 kColorBase = 0xA318u;
        constexpr u32 kColorStride = 15u;
        if (kBytes == 12u) {
            EmitSetContextReg1(dst, kColorBase + slot * kColorStride + 4u, 0u);
        } else {
            const u32 off = EmitSetContextRegN(dst, kColorBase + slot * kColorStride, 11u, target);
            // CommandProcessor::SetContextRegHints & ZeroCp read CbDbExtent from the 2-dword
            // IT_NOP immediately following CB_COLOR*_BASE (target[6] on SDK < 4.0).
            dst[off] = 0xC0001000u;
            dst[off + 1u] = target[6];
        }
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi))
ReplaceSetDepthRenderTargetFast(u64, const Core::FastEntryArgs* a) {
    const auto* target = reinterpret_cast<const u32*>(a->rsi);
    const bool present =
        target != nullptr && (target[3] != 0u || ((target[6] >> 11) & 0x7FFu) != 0u);
    const u32 kBytes = present ? 96u : 24u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    static thread_local uint32_t s_db_env_epoch = ~0u;
    static thread_local bool s_skip_noop_db_close = true;
    if (const uint32_t ep = bb_env_cache_epoch(); ep != s_db_env_epoch) {
        s_db_env_epoch = ep;
        s_skip_noop_db_close = !bb_env_off("BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE");
    }
    const auto* gvk = BinePs4::GameVk();
    const bool defer_close = s_skip_noop_db_close && HookDirectEnabledFast(gvk) &&
                             gvk->hook_direct_on && gvk->hook_direct_on() != 0;
    if (GameVkEnabledFast(gvk) && !defer_close) {
        gvk->close_dcb_span(a->rdi, 0u, 0u);
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetDepthRenderTarget(a->rdi, target, kBytes);
    }
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_depth_render_target(a->rdi, target);
    }
    if (target != nullptr) {
        Gcn::DepthBuffer db{};
        std::memcpy(&db, target, sizeof(db));
        if (db.DepthValid() && db.DepthAddress() != 0u) {
            BbGnmObjects::PublishDepthTarget(db.DepthAddress());
        }
        if (db.StencilValid() && db.StencilAddress() != 0u &&
            db.StencilAddress() != db.DepthAddress()) {
            BbGnmObjects::PublishDepthTarget(db.StencilAddress(), false);
        }
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        if (!present) {
            const u32 zeros[2] = {0u, 0u};
            const u32 off = EmitSetContextRegN(dst, 0xA010u, 2u, zeros);
            PadWithNop(dst, off, 6u);
        } else {
            u32 off = EmitSetContextRegN(dst, 0xA010u, 8u, target);
            off += EmitSetContextReg1(dst + off, 0xA00Fu, target[11]);
            off += EmitSetContextReg1(dst + off, 0xA002u, target[8]);
            off += EmitSetContextReg1(dst + off, 0xA005u, target[9]);
            off += EmitSetContextReg1(dst + off, 0xA2AFu, target[10]);
            // CommandProcessor::SetContextRegHints & ZeroCp read CbDbExtent from the 2-dword
            // IT_NOP at dword 22..23 (values[20..21]). Preserve unpadded m_size (target[12])
            // so 1920x1080 depth targets are not inflated to macro-tile height 1088.
            const u32 db_extent = BbGnmHle::ExtractDepthRenderTargetExtent(target);
            dst[off] = 0xC0001000u;
            dst[off + 1u] = db_extent;
        }
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetPrimitiveTypeFast(u64, const Core::FastEntryArgs* a) {
    constexpr u32 kBytes = 12u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 val = u32(a->rsi) & 0x3Fu;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPrimitiveType(a->rdi, val, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_reg(a->rdi, kBytes, 0xC242u, val, 0x10751C0u);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        EmitSetUconfigReg1(reinterpret_cast<u32*>(cmdptr), 0xC242u, val);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetIndexSizeFast(u64, const Core::FastEntryArgs* a) {
    constexpr u32 kBytes = 8u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 val = u32(a->rsi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetIndexSize(a->rdi, val, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_index_size(a->rdi, val);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* pkt = reinterpret_cast<u32*>(cmdptr);
        pkt[0] = MakeType3(BbCp::Op::IndexType, 1u);
        pkt[1] = val;
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetIndexBufferFast(u64, const Core::FastEntryArgs* a) {
    constexpr u32 kBytes = 12u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u64 index_addr = a->rsi;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetIndexBuffer(a->rdi, index_addr, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_index_buffer(a->rdi, index_addr);
    }
    if (index_addr != 0u) {
        BbGnmObjects::PublishTransientBuffer(index_addr & ~1ull, 0u);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* pkt = reinterpret_cast<u32*>(cmdptr);
        pkt[0] = MakeType3(BbCp::Op::IndexBase, 2u);
        pkt[1] = static_cast<u32>(index_addr);
        pkt[2] = static_cast<u32>(index_addr >> 32) & 0xFFu;
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetVgtControlFast(u64, const Core::FastEntryArgs* a) {
    const u32 val = (u32(a->rsi) & 0xFFFFu) | ((u32(a->rdx) & 1u) << 16) |
                    ((u32(a->rcx) & 1u) << 20);
    return ReplaceSingleContextReg(a->rdi, 0xA2AAu, val, 0x1075960u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetActiveShaderStagesFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA2D5u, u32(a->rsi), 0x1076030u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetViewportFast(u64, const Core::FastEntryArgs* a) {
    const u32 vp_id = u32(a->rsi);
    const auto* scale = reinterpret_cast<const u32*>(a->rdx);
    const auto* offset = reinterpret_cast<const u32*>(a->rcx);
    if (vp_id >= 16u || scale == nullptr || offset == nullptr) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kBytes = 48u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 dmin = FastXmmU32(a, 0);
    const u32 dmax = FastXmmU32(a, 1);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetViewport(a->rdi, vp_id, dmin, dmax, scale, offset,
                                                   kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_viewport(a->rdi, vp_id, dmin, dmax, scale, offset);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        const u32 z[2] = {dmin, dmax};
        const u32 xform[6] = {scale[0], offset[0], scale[1], offset[1], scale[2], offset[2]};
        const u32 off = EmitSetContextRegN(dst, 0xA0B4u + vp_id * 2u, 2u, z);
        EmitSetContextRegN(dst + off, 0xA10Fu + vp_id * 6u, 6u, xform);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetScreenScissorFast(u64, const Core::FastEntryArgs* a) {
    const u32 tl = (u32(a->rsi) & 0xFFFFu) | ((u32(a->rdx) & 0xFFFFu) << 16);
    const u32 br = (u32(a->rcx) & 0xFFFFu) | ((u32(a->r8) & 0xFFFFu) << 16);
    return ReplacePairContextReg(a->rdi, 0xA00Cu, tl, br, 0x1076790u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetDbRenderControlFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA000u, u32(a->rsi), 0x10769E0u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetClipControlFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA204u, u32(a->rsi), 0x1076B30u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetPrimitiveSetupFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA205u, u32(a->rsi), 0x1076E00u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetScanModeControlFast(u64, const Core::FastEntryArgs* a) {
    const u32 val = (u32(a->rsi) & 1u) | ((u32(a->rdx) & 1u) << 1);
    return ReplaceSingleContextReg(a->rdi, 0xA292u, val, 0x1077150u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetCbControlFast(u64, const Core::FastEntryArgs* a) {
    const u32 val = ((u32(a->rdx) << 16) & 0xFF0000u) | ((u32(a->rsi) << 4) & 0x70u);
    return ReplaceSingleContextReg(a->rdi, 0xA202u, val, 0x1073320u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetStencilOpControlFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA10Bu, u32(a->rsi) & 0x00FFFFFFu, 0x1073450u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetDepthStencilDisableFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA200u, 0u, 0x10734C0u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetDepthBoundsRangeFast(u64, const Core::FastEntryArgs* a) {
    return ReplacePairContextReg(a->rdi, 0xA008u, FastXmmU32(a, 0), FastXmmU32(a, 1), 0x1073580u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetIndexOffsetFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA102u, u32(a->rsi), 0x1074040u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetNumInstancesFast(u64, const Core::FastEntryArgs* a) {
    constexpr u32 kBytes = 8u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 count = u32(a->rsi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetNumInstances(a->rdi, count, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_num_instances(a->rdi, count);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* pkt = reinterpret_cast<u32*>(cmdptr);
        pkt[0] = MakeType3(BbCp::Op::NumInstances, 1u);
        pkt[1] = count;
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi))
ReplaceSetVertexQuantizationFast(u64, const Core::FastEntryArgs* a) {
    const u32 val = (u32(a->rsi) & 3u) | ((u32(a->rdx) & 7u) << 2) | ((u32(a->rcx) & 3u) << 5);
    return ReplaceSingleContextReg(a->rdi, 0xA2F9u, val, 0x1076560u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetViewportTransformControlFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA206u, u32(a->rsi) & 0xF3Fu, 0x1076850u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetLineWidthFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA282u, u32(a->rsi) & 0xFFFFu, 0x1076EF0u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetClampFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA2DFu, FastXmmU32(a, 0), 0x1076FA0u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetZFormatFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceSingleContextReg(a->rdi, 0xA2DEu, u32(a->rsi), 0x1077000u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetFrontFast(u64, const Core::FastEntryArgs* a) {
    return ReplacePairContextReg(a->rdi, 0xA2E0u, FastXmmU32(a, 0), FastXmmU32(a, 1), 0x1077060u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetPolygonOffsetBackFast(u64, const Core::FastEntryArgs* a) {
    return ReplacePairContextReg(a->rdi, 0xA2E2u, FastXmmU32(a, 0), FastXmmU32(a, 1), 0x10770D0u);
}

Outcome __attribute__((sysv_abi))
ReplaceSetVertexReuseEnableFast(u64, const Core::FastEntryArgs* a) {
    return ReplacePairContextReg(a->rdi, 0xA2A8u, u32(a->rsi), u32(a->rdx), 0x1074F90u);
}

// ---- Graphics User-Data & Sharps --------------------------------------------------------------

Outcome __attribute__((sysv_abi)) ReplaceSetVsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    if (BbGnmLib::MatchedSdk(tag) == kSdk400) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const auto* vals = reinterpret_cast<const u32*>(a->rcx);
    if (vals != nullptr && (BbGnmObjects::Enabled() || BbGnmConsts::SliceTracking())) {
        Gcn::Buffer buf{};
        std::memcpy(&buf, vals, sizeof(buf));
        if (buf.Valid() && buf.base_address != 0u) {
            if (BbGnmObjects::Enabled()) {
                BbGnmObjects::PublishTransientBuffer(buf.base_address, buf.GetSize());
            }
            if (BbGnmConsts::SliceTracking()) {
                BbGnmConsts::NoteSlice(buf.base_address, buf.GetSize(),
                                       BbGnmConsts::Origin::DcbSetVsharp);
            }
        }
    }
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 4u, vals, true, false,
                                0x10761A0u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetTsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    if (BbGnmLib::MatchedSdk(tag) == kSdk400) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    if (a->rcx != 0u) {
        BbGnmAdmitContracts::PrewarmImageFromGuest(a->rcx);
        if (BbGnmObjects::Enabled()) {
            Gcn::Image img{};
            std::memcpy(&img, reinterpret_cast<const void*>(a->rcx), sizeof(img));
            if (img.Valid() && img.Address() != 0u) {
                BbGnmObjects::PublishBoundTexture(img.Address(), u32(img.width) + 1u,
                                                  u32(img.height) + 1u);
            }
        }
    }
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 8u,
                                reinterpret_cast<const u32*>(a->rcx), true, false, 0x1076240u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetSsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    if (BbGnmLib::MatchedSdk(tag) == kSdk400) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    if (BbGnmAdmitContracts::Enabled() && a->rcx != 0u) {
        BbGnmAdmitContracts::PrewarmSamplerFromGuest(a->rcx);
    }
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 4u,
                                reinterpret_cast<const u32*>(a->rcx), true, false, 0x10762F0u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetVsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    const auto* vals = reinterpret_cast<const u32*>(a->rcx);
    if (vals != nullptr && (BbGnmObjects::Enabled() || BbGnmConsts::SliceTracking())) {
        Gcn::Buffer buf{};
        std::memcpy(&buf, vals, sizeof(buf));
        if (buf.Valid() && buf.base_address != 0u) {
            if (BbGnmObjects::Enabled()) {
                BbGnmObjects::PublishTransientBuffer(buf.base_address, buf.GetSize());
            }
            if (BbGnmConsts::SliceTracking()) {
                BbGnmConsts::NoteSlice(buf.base_address, buf.GetSize(),
                                       BbGnmConsts::Origin::DcbSetVsharp);
            }
        }
    }
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 4u, vals, true, false,
                                0x626220u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetTsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    if (a->rcx != 0u) {
        BbGnmAdmitContracts::PrewarmImageFromGuest(a->rcx);
    }
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 8u,
                                reinterpret_cast<const u32*>(a->rcx), true, false, 0x6262C0u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetSsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    if (BbGnmAdmitContracts::Enabled() && a->rcx != 0u) {
        BbGnmAdmitContracts::PrewarmSamplerFromGuest(a->rcx);
    }
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 4u,
                                reinterpret_cast<const u32*>(a->rcx), true, false, 0x626370u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetPointerFast(u64, const Core::FastEntryArgs* a) {
    const u32 stage = u32(a->rsi);
    const u32 start_slot = u32(a->rdx);
    const u64 pointer = a->rcx;
    const u32 base_reg = StageUserDataBase(stage);
    if (base_reg == 0u || start_slot > 14u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kBytes = 16u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPointerInUserData(a->rdi, stage, start_slot, pointer,
                                                            kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_pointer_in_user_data(a->rdi, stage, start_slot, pointer);
    }
    NoteLibTicket(cmdptr);
    static const bool trap_on_hook =
        Vulkan::V2ReadyHookTraps::GetMode() != Vulkan::V2ReadyHookTraps::Mode::Off;
    if (trap_on_hook && pointer != 0u) {
        Vulkan::V2ReadyHookTraps::ArmPointer(pointer);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        const u32 pair[2] = {static_cast<u32>(pointer), static_cast<u32>(pointer >> 32)};
        EmitSetShRegN(reinterpret_cast<u32*>(cmdptr), base_reg + start_slot, 2u, pair,
                      stage == 0u);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetUserDataFast(u64, const Core::FastEntryArgs* a) {
    const u32 val = u32(a->rcx);
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), 1u, &val, false,
                                u32(a->rsi) == 0u, 0x1076380u);
}

Outcome __attribute__((sysv_abi)) ReplaceSetUserDataRegionFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceUserDataBlock(a->rdi, u32(a->rsi), u32(a->rdx), u32(a->r8),
                                reinterpret_cast<const u32*>(a->rcx), true, u32(a->rsi) == 0u,
                                0x1076400u);
}

// ---- Graphics Shaders -------------------------------------------------------------------------

Outcome __attribute__((sysv_abi)) ReplaceSetPsShaderUsageFast(u64, const Core::FastEntryArgs* a) {
    const auto* values = reinterpret_cast<const u32*>(a->rsi);
    const u32 count = u32(a->rdx);
    if (values == nullptr || count == 0u || count > 32u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const u32 kBytes = (2u + count) * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPsShaderUsage(a->rdi, values, count, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_user_data(a->rdi, kBytes, 0u, 0u, count, values, 0x1075000u);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        EmitSetContextRegN(reinterpret_cast<u32*>(cmdptr), 0xA191u, count, values);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetPsShader350Fast(u64 tag, const Core::FastEntryArgs* a) {
    return ReplacePsShader350Common(tag, a->rdi, reinterpret_cast<const u32*>(a->rsi), false);
}

Outcome __attribute__((sysv_abi))
ReplaceUpdatePsShader350Fast(u64 tag, const Core::FastEntryArgs* a) {
    return ReplacePsShader350Common(tag, a->rdi, reinterpret_cast<const u32*>(a->rsi), true);
}

Outcome __attribute__((sysv_abi)) ReplaceSetVsShaderFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceVsShaderCommon(a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), false);
}

Outcome __attribute__((sysv_abi)) ReplaceUpdateVsShaderFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceVsShaderCommon(a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), true);
}

Outcome __attribute__((sysv_abi)) ReplaceSetEsShaderFast(u64, const Core::FastEntryArgs* a) {
    const auto* es_regs = reinterpret_cast<const u32*>(a->rsi);
    const u32 modifier = u32(a->rdx);
    if (es_regs == nullptr || es_regs[1] != 0u || (modifier & 0xFCFFFC3Fu) != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kDwords = 20u;
    constexpr u32 kBytes = kDwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetEsShader(a->rdi, es_regs, modifier, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_es_shader(a->rdi, es_regs, modifier, 0);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        const u32 rsrc1 = modifier == 0u ? es_regs[2] : ((es_regs[2] & 0xFCFFFC3Fu) | modifier);
        const u32 sh[4] = {es_regs[0], 0u, rsrc1, es_regs[3]};
        const u32 off = EmitSetShRegN(dst, 0x2CC8u, 4u, sh);
        PadWithNop(dst, off, kDwords);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceSetLsShaderFast(u64, const Core::FastEntryArgs* a) {
    const auto* ls_regs = reinterpret_cast<const u32*>(a->rsi);
    const u32 modifier = u32(a->rdx);
    if (ls_regs == nullptr || ls_regs[1] != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const u32 allowed = (modifier & 0xFFFFFC3Fu) == 0u ? 0xFFFFFC3Fu : 0xFCFFFC3Fu;
    if ((modifier & allowed) != 0u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kDwords = 23u;
    constexpr u32 kBytes = kDwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetLsShader(a->rdi, ls_regs, modifier, kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_ls_shader(a->rdi, ls_regs, modifier, 0);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        auto* dst = reinterpret_cast<u32*>(cmdptr);
        const u32 rsrc1 = modifier == 0u ? ls_regs[2] : ((ls_regs[2] & allowed) | modifier);
        const u32 sh[4] = {ls_regs[0], 0u, rsrc1, ls_regs[3]};
        const u32 off = EmitSetShRegN(dst, 0x2D48u, 4u, sh);
        PadWithNop(dst, off, kDwords);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

// ---- ConstantCommandBuffer (`ccb.*`) ----------------------------------------------------------

namespace {

inline Outcome ReplaceCcbIncrementCeCommon(u64 ccb, u32 inc_val, u32 hook_id) noexcept {
    constexpr u32 kBytes = 8u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(ccb, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            ccb, 2u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::IncrementCeCounter,
                .pkt_dwords = 2u,
                .a2 = inc_val,
                .hook_id = hook_id,
            });
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::IncrementCeCounter, 1u);
    pkt[1] = inc_val;
    CommitCommandPtr(ccb, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

} // namespace

Outcome __attribute__((sysv_abi)) ReplaceCcbIncrementCeFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceCcbIncrementCeCommon(a->rdi, 1u, 0x11FD190u);
}

Outcome __attribute__((sysv_abi))
ReplaceCcbIncrementCeDispatchDrawFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceCcbIncrementCeCommon(a->rdi, 3u, 0x11FD1E0u);
}

Outcome __attribute__((sysv_abi))
ReplaceCcbWaitOnDeCounterDiffFast(u64, const Core::FastEntryArgs* a) {
    constexpr u32 kBytes = 8u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u32 diff = u32(a->rsi);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            a->rdi, 2u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::WaitOnDeCounterDiff,
                .pkt_dwords = 2u,
                .a2 = diff,
                .hook_id = 0x11FD230u,
            });
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::WaitOnDeCounterDiff, 1u);
    pkt[1] = diff;
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceCcbDumpConstRamFast(u64, const Core::FastEntryArgs* a) {
    // 0x11fd280: cpRamDump(void* dstGpuAddr [rsi], u32 srcByteOff [edx], u32 dwSize [ecx]) -> 5 dw
    constexpr u32 kBytes = 20u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const u64 dst_addr = a->rsi & 0xFFFFFFFFFFFFull;
    const u32 ram_off = u32(a->rdx) & 0xFFFFu;
    u32 dw_size = u32(a->rcx);
    if (ram_off > 0xBFFFu || (u64(dw_size) << 2) > 0xC000ull ||
        u64(ram_off) + (u64(dw_size) << 2) > 0xC000ull) {
        dw_size = 0u;
    }
    if (dw_size != 0u && dst_addr != 0ull) {
        BbGnmObjects::PublishTransientBuffer(dst_addr & ~0x3ull, dw_size * 4u);
    }
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            a->rdi, 5u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::DumpConstRam,
                .pkt_dwords = 5u,
                .a0 = dst_addr,
                .a1 = ram_off,
                .a2 = dw_size & 0x7FFFu,
                .hook_id = 0x11FD280u,
            });
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::DumpConstRam, 4u);
    pkt[1] = ram_off;
    pkt[2] = dw_size & 0x7FFFu;
    pkt[3] = static_cast<u32>(dst_addr) & ~0x3u;
    pkt[4] = static_cast<u32>(dst_addr >> 32) & 0xFFFFu;
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceCcbWriteConstRamFast(u64, const Core::FastEntryArgs* a) {
    // 0x11fd320: writeToCpRam(u32 dstByteOff [esi], const void* src [rdx], u32 dwSize [ecx])
    const u32 byte_off = u32(a->rsi) & 0xFFFFu;
    const u32 dw_size = u32(a->rcx);
    if (dw_size == 0u || a->rdx == 0ull || byte_off > 0xBFFFu || (u64(dw_size) << 2) > 0xC000ull ||
        u64(byte_off) + (u64(dw_size) << 2) > 0xC000ull) {
        // Out-of-bounds / zero-size early-out matches libGnm no-op behavior.
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const u32 needed_dwords = 2u + dw_size;
    const u32 kBytes = needed_dwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    const auto* src = reinterpret_cast<const u32*>(a->rdx);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        const u32 w0 = src[0];
        const u32 w1 = dw_size >= 2u ? src[1] : 0u;
        BbCp::ZeroCp::EmitCcbHookRecord(
            a->rdi, needed_dwords,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::WriteConstRam,
                .pkt_dwords = static_cast<u8>(needed_dwords > 255u ? 255u : needed_dwords),
                .flags = 0u,
                .a0 = u64(w0) | (u64(w1) << 32),
                .a1 = byte_off,
                .a2 = dw_size,
                .hook_id = 0x11FD320u,
            });
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::WriteConstRam, 1u + dw_size);
    pkt[1] = byte_off;
    std::memcpy(pkt + 2u, src, static_cast<std::size_t>(dw_size) * sizeof(u32));
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, false);
    return Replaced();
}

Outcome __attribute__((sysv_abi))
ReplaceCcbAllocateCpRamWriteFast(u64, const Core::FastEntryArgs* a) {
    // 0x11fd3e0: allocateCpRamWrite(u32 dstByteOff [esi], u32 dwSize [edx]) -> returns cmdptr + 8
    const u32 byte_off = u32(a->rsi);
    const u32 dw_size = u32(a->rdx);
    if ((byte_off & ~0xFFFCu) != 0u || byte_off > 0xBFFFu || dw_size == 0u || dw_size > 0x3000u ||
        u64(byte_off) + u64(dw_size) * 4ull > 0xC000ull) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    const u32 needed_dwords = 2u + dw_size;
    const u32 kBytes = needed_dwords * 4u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            a->rdi, needed_dwords,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::WriteConstRam,
                .pkt_dwords = static_cast<u8>(needed_dwords > 255u ? 255u : needed_dwords),
                .flags = 1u,
                .a0 = 0ull,
                .a1 = byte_off,
                .a2 = dw_size,
                .hook_id = 0x11FD3E0u,
            });
    }
    auto* pkt = reinterpret_cast<u32*>(cmdptr);
    pkt[0] = MakeType3(BbCp::Op::WriteConstRam, 1u + dw_size);
    pkt[1] = byte_off;
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    AddReplaceStats(1u, 8u, 0u);
    return Replaced(cmdptr + 8u);
}

// ---- DispatchCommandBuffer (`dispatch.*`) User-Data -------------------------------------------

Outcome __attribute__((sysv_abi)) ReplaceAcbSetVsharpFast(u64, const Core::FastEntryArgs* a) {
    const auto* vals = reinterpret_cast<const u32*>(a->rdx);
    if (vals != nullptr && (BbGnmObjects::Enabled() || BbGnmConsts::SliceTracking())) {
        Gcn::Buffer buf{};
        std::memcpy(&buf, vals, sizeof(buf));
        if (buf.Valid() && buf.base_address != 0u) {
            if (BbGnmObjects::Enabled()) {
                BbGnmObjects::PublishTransientBuffer(buf.base_address, buf.GetSize());
            }
            if (BbGnmConsts::SliceTracking()) {
                BbGnmConsts::NoteSlice(buf.base_address, buf.GetSize(),
                                       BbGnmConsts::Origin::DcbSetVsharp);
            }
        }
    }
    return ReplaceUserDataBlock(a->rdi, 0u /*Cs*/, u32(a->rsi), 4u, vals, true, true, 0x108AAD0u);
}

Outcome __attribute__((sysv_abi)) ReplaceAcbSetTsharpFast(u64, const Core::FastEntryArgs* a) {
    if (a->rdx != 0u) {
        BbGnmAdmitContracts::PrewarmImageFromGuest(a->rdx);
    }
    return ReplaceUserDataBlock(a->rdi, 0u /*Cs*/, u32(a->rsi), 8u,
                                reinterpret_cast<const u32*>(a->rdx), true, true, 0x108AB60u);
}

Outcome __attribute__((sysv_abi)) ReplaceAcbSetSsharpFast(u64, const Core::FastEntryArgs* a) {
    if (BbGnmAdmitContracts::Enabled() && a->rdx != 0u) {
        BbGnmAdmitContracts::PrewarmSamplerFromGuest(a->rdx);
    }
    return ReplaceUserDataBlock(a->rdi, 0u /*Cs*/, u32(a->rsi), 4u,
                                reinterpret_cast<const u32*>(a->rdx), true, true, 0x108AC00u);
}

Outcome __attribute__((sysv_abi)) ReplaceAcbSetPointerFast(u64, const Core::FastEntryArgs* a) {
    const u32 start_slot = u32(a->rsi);
    const u64 pointer = a->rdx;
    if (start_slot > 14u) {
        NoteUnsupportedFallback();
        return RunOriginal();
    }
    constexpr u32 kBytes = 16u;
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReserveCommandSpace(a->rdi, kBytes, beginptr, endptr, cmdptr)) {
        NoteOverflowFallback();
        return RunOriginal();
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPointerInUserData(a->rdi, 0u /*Cs*/, start_slot, pointer,
                                                            kBytes);
    }
    const auto* gvk = BinePs4::GameVk();
    if (ShouldNotifyHookDirectPerCall(gvk)) {
        gvk->observe_hook_set_pointer_in_user_data(a->rdi, 0u /*Cs*/, start_slot, pointer);
    }
    NoteLibTicket(cmdptr);
    static const bool trap_on_hook =
        Vulkan::V2ReadyHookTraps::GetMode() != Vulkan::V2ReadyHookTraps::Mode::Off;
    if (trap_on_hook && pointer != 0u) {
        Vulkan::V2ReadyHookTraps::ArmPointer(pointer);
    }
    const bool elide = IsElideMode();
    if (elide) {
        if (NopGuardEnabled()) {
            WriteNopGuard(cmdptr, kBytes);
        }
    } else {
        const u32 pair[2] = {static_cast<u32>(pointer), static_cast<u32>(pointer >> 32)};
        EmitSetShRegN(reinterpret_cast<u32*>(cmdptr), 0x2E40u + start_slot, 2u, pair, true);
    }
    CommitCommandPtr(a->rdi, cmdptr + kBytes);
    NoteReplaced(kBytes, elide);
    return Replaced();
}

Outcome __attribute__((sysv_abi)) ReplaceAcbSetUserDataFast(u64, const Core::FastEntryArgs* a) {
    const u32 val = u32(a->rdx);
    return ReplaceUserDataBlock(a->rdi, 0u /*Cs*/, u32(a->rsi), 1u, &val, false, true, 0x108ADA0u);
}

Outcome __attribute__((sysv_abi))
ReplaceAcbSetUserDataRegionFast(u64, const Core::FastEntryArgs* a) {
    return ReplaceUserDataBlock(a->rdi, 0u /*Cs*/, u32(a->rsi), u32(a->rcx),
                                reinterpret_cast<const u32*>(a->rdx), true, true, 0x108AD00u);
}

} // namespace BbGnmDcbReplace

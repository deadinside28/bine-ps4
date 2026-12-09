// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_hook_direct.h"
#include "gnm_lib/gnm_hle_direct_state.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

#include "cp/command_processor.h"
#include "cp/cp_packets.h"
#include "render/game_vk_recorder.h"
#include "render/game_vk_state.h"
#include "shim/bb_env.h"

namespace Vulkan::GameVkDirect {

void HookDirectStreamDeleter::operator()(HookDirectStream* p) const noexcept {
    delete p;
}

namespace {

std::atomic<u64> g_hd_direct_draws{0};
std::atomic<u64> g_hd_fallback_draws{0};
std::atomic<u64> g_hd_covered_bytes{0};
std::atomic<u64> g_hd_gap_bytes{0};
std::atomic<u64> g_hd_gap_packets{0};
std::atomic<u64> g_hd_uncovered_ops{0};
std::atomic<u64> g_hd_verify_checks{0};
std::atomic<u64> g_hd_verify_mismatches{0};
std::atomic<u64> g_hd_verify_field_mismatches{0};
std::atomic<u32> g_hd_verify_print_budget{0};

constexpr u32 kMaxVerifyPrints = 32;
constexpr u32 kGapHistSlots = 512;

struct GapHistSlot {
    std::atomic<u64> key{0}; // (last_hook_id << 32) | opcode
    std::atomic<u64> bytes{0};
    std::atomic<u64> pkts{0};
};
std::array<GapHistSlot, kGapHistSlots> g_gap_hist{};
constexpr u32 kFbHistSlots = 64;
struct FbHistSlot {
    std::atomic<u32> hook_id{0};
    std::atomic<u64> draws{0};
};
std::array<FbHistSlot, kFbHistSlots> g_fb_hist{};

void RecordFbHist(u32 hook_id) noexcept {
    const u32 h = (hook_id * 0x9E3779B1u) & (kFbHistSlots - 1u);
    for (u32 probe = 0; probe < kFbHistSlots; ++probe) {
        FbHistSlot& s = g_fb_hist[(h + probe) & (kFbHistSlots - 1u)];
        u32 cur = s.hook_id.load(std::memory_order_relaxed);
        if (cur == 0) {
            u32 expected = 0;
            if (!s.hook_id.compare_exchange_strong(expected, hook_id, std::memory_order_relaxed)) {
                cur = expected;
            } else {
                cur = hook_id;
            }
        }
        if (cur == hook_id) {
            s.draws.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
}

void RecordGapHist(u32 last_hook_id, u32 op, u32 /*reg_off*/, u32 pkt_bytes) noexcept {
    const u64 key = (u64(last_hook_id) << 32) | (u64(op) & 0xFFFFu);
    const u32 h = u32((key ^ (key >> 32)) * 0x9E3779B1u) & (kGapHistSlots - 1u);
    for (u32 probe = 0; probe < kGapHistSlots; ++probe) {
        GapHistSlot& s = g_gap_hist[(h + probe) & (kGapHistSlots - 1u)];
        u64 cur = s.key.load(std::memory_order_relaxed);
        if (cur == 0) {
            u64 expected = 0;
            if (!s.key.compare_exchange_strong(expected, key, std::memory_order_relaxed)) {
                cur = expected;
            } else {
                cur = key;
            }
        }
        if (cur == key) {
            s.bytes.fetch_add(pkt_bytes, std::memory_order_relaxed);
            s.pkts.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
}

HookDirectMode ParseHookDirectMode() noexcept {
    const char* v = bb_env("BB_GAME_VK_DIRECT_HOOK_DIRECT");
    if (v == nullptr || v[0] == '\0') {
        return HookDirectMode::On;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return HookDirectMode::Off;
    }
    if (std::strcmp(v, "verify") == 0 || std::strcmp(v, "VERIFY") == 0) {
        return HookDirectMode::Verify;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0) {
        return HookDirectMode::On;
    }
    return HookDirectMode::Off;
}

[[nodiscard]] constexpr u8 ShaderOwnedStaticStageMask(u32 word) noexcept {
    switch (word) {
    case 0xA207u: // PA_CL_VS_OUT_CNTL
    case 0xA1B1u: // SPI_VS_OUT_CONFIG
    case 0xA1C3u: // SPI_SHADER_POS_FORMAT
        return 1u;
    case 0xA1C4u: // SPI_SHADER_Z_FORMAT
    case 0xA1C5u: // SPI_SHADER_COL_FORMAT
    case 0xA1B3u: // SPI_PS_INPUT_ENA
    case 0xA1B4u: // SPI_PS_INPUT_ADDR
    case 0xA1B6u: // SPI_PS_IN_CONTROL
    case 0xA1B8u: // SPI_BARYC_CNTL
    case 0xA203u: // DB_SHADER_CONTROL
    case 0xA08Fu: // CB_SHADER_MASK
        return 2u;
    default:
        return 0u;
    }
}

HookDirectStateView MakeView(HookDirectStream& hd) noexcept {
    return {
        hd.shadow,
        hd.known,
        hd.written_snapshot_words,
        hd.seed_version,
        hd.static_regs_version,
        hd.dynamic_version,
        hd.clear_state_seen,
        hd.predicated,
        &hd.delta,
        &hd.dirty_flags,
        &hd.dirty_vs_ud_slots,
        &hd.dirty_ps_ud_slots,
        nullptr,
        &hd.non_program_static_version,
        &hd.shader_reg_override_mask,
    };
}

void MarkKnownView(HookDirectStateView& dst, u32 word, u32 count,
                   bool caller_tracks_static_dirty = false, bool dyn_tmask = false,
                   bool db_ctl_keeps_pass = false) noexcept {
    if (count == 0 || word >= Gcn::Regs::NumRegs) {
        return;
    }
    const u32 last = std::min(word + count, Gcn::Regs::NumRegs) - 1;
    const bool track_dirty = dst.dirty_flags != nullptr && dst.dirty_vs_ud_slots != nullptr &&
                             dst.dirty_ps_ud_slots != nullptr;
    if (RegTableFastEnabled()) {
        for (u32 bit = word; bit <= last; ++bit) {
            if (Gcn::CompactRegIndex(bit) < Gcn::kCompactShGfxBase) {
                continue;
            }
            const bool was_known = dst.known.TestAndSet(bit);
            if (!was_known) {
                const RegDirtyInfo info = kRegDirtyInfoTable[bit];
                if (track_dirty) {
                    AccumulateRegDirty(info, *dst.dirty_flags, *dst.dirty_vs_ud_slots,
                                       *dst.dirty_ps_ud_slots);
                }
                if (info.InSnapshot()) {
                    dst.written_snapshot_words.push_back(bit);
                    ++dst.seed_version;
    if (dst.pass_scale_version != nullptr) {
        ++*dst.pass_scale_version;
    }
                    if (info.HasStaticMask() && StaticSeedWordMask(bit) != 0) {
                        ++dst.static_regs_version;
                        if (dst.non_program_static_version != nullptr) {
                            ++*dst.non_program_static_version;
                        }
                    } else {
                        ++dst.dynamic_version;
                    }
                }
            }
        }
        return;
    }
    for (u32 bit = word; bit <= last; ++bit) {
        if (Gcn::CompactRegIndex(bit) < Gcn::kCompactShGfxBase) {
            continue;
        }
        const bool was_known = dst.known.TestAndSet(bit);
        const RegDirtyInfo info = kRegDirtyInfoTable[bit];
        const bool in_snap = info.InSnapshot();
        const bool is_static =
            in_snap &&
            StaticSeedWordMask(bit, true, false, false, false, false, dyn_tmask) != 0;
        if (track_dirty) {
            u32 d = info.dirty_flags;
            if (in_snap) {
                if (is_static && was_known && caller_tracks_static_dirty) {
                    d = (d & ~DirtyFlags::kStaticRegs) | DirtyFlags::kDynamicRegs;
                } else if (bit == 0xA08Eu && dyn_tmask) {
                    d = (d & ~(DirtyFlags::kStaticRegs | DirtyFlags::kPassTargets)) |
                        DirtyFlags::kDynamicRegs;
                } else if (bit == 0xA000u && db_ctl_keeps_pass) {
                    d &= ~DirtyFlags::kPassTargets;
                }
            }
            *dst.dirty_flags |= d;
            if (info.IsVsUd()) {
                *dst.dirty_vs_ud_slots |= u16(1u << info.ud_slot);
            } else if (info.IsPsUd()) {
                *dst.dirty_ps_ud_slots |= u16(1u << info.ud_slot);
            }
        }
        if (!was_known && in_snap) {
            dst.written_snapshot_words.push_back(bit);
            ++dst.seed_version;
    if (dst.pass_scale_version != nullptr) {
        ++*dst.pass_scale_version;
    }
            if (is_static) {
                ++dst.static_regs_version;
                if (dst.non_program_static_version != nullptr) {
                    ++*dst.non_program_static_version;
                }
            } else {
                ++dst.dynamic_version;
            }
            if (bit == 0xC242u && DynamicTopologyEnabled()) {
                ++dst.dynamic_version;
            }
        }
    }
}

void MarkKnownHd(HookDirectStream& hd, u32 word, u32 count,
                 bool caller_tracks_static_dirty = false, bool dyn_tmask = false,
                 bool db_ctl_keeps_pass = false) noexcept {
    HookDirectStateView view = MakeView(hd);
    MarkKnownView(view, word, count, caller_tracks_static_dirty, dyn_tmask, db_ctl_keeps_pass);
}

void NoteProgramChange(u32 word, u32 old_val, u32 new_val, bool& seed_changed,
                       bool& static_changed) noexcept {
    if (old_val == new_val) {
        return;
    }
    if (word == 0xA2D5) { // VGT_SHADER_STAGES_EN
        seed_changed = true;
        static_changed = true;
        return;
    }
    // Program LO/HI registers: PS 0x2C08/9, VS 0x2C48/9, GS 0x2C88/9, ES 0x2CC8/9, HS 0x2D08/9,
    // LS 0x2D48/9. (Only bits 0..7 of HI are address bits, matching ShaderProgram::Address<u64>).
    if (word >= 0x2C08 && word <= 0x2D49) {
        const u32 off = (word - 0x2C08) & 0x3Fu;
        if (off == 0) {
            seed_changed = true;
        } else if (off == 1 && (old_val & 0xFFu) != (new_val & 0xFFu)) {
            seed_changed = true;
        }
    }
}

[[nodiscard]] inline bool HookDirectFastWriteEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_HOOK_DIRECT_FAST_WRITE");
    return enabled;
}

inline void WriteUserDataFastView(HookDirectStateView& dst, bool is_vs, u32 start_slot, u32 count,
                                  const u32* values, bool record_delta) noexcept {
    const u32 base_word = is_vs ? 0x2C4Cu : 0x2C0Cu;
    const u32 c_base = (is_vs ? (Gcn::kCompactShGfxBase + 0x4Cu) : (Gcn::kCompactShGfxBase + 0x0Cu)) +
                       start_slot;
    static_assert((Gcn::kCompactShGfxBase + 0x0Cu) >> 6 == 1u);
    static_assert((Gcn::kCompactShGfxBase + 0x1Bu) >> 6 == 1u);
    static_assert((Gcn::kCompactShGfxBase + 0x4Cu) >> 6 == 2u);
    static_assert((Gcn::kCompactShGfxBase + 0x5Bu) >> 6 == 2u);
    u64& kword = dst.known.pages[is_vs ? 2u : 1u];
    u32* const compact = dst.shadow.CompactData();
    SpanDeltaTracker* const delta = record_delta ? dst.delta : nullptr;
    u16 dirty_mask = 0u;
    if (delta == nullptr) {
        for (u32 i = 0; i < count; ++i) {
            const u32 c_idx = c_base + i;
            const u32 new_val = values[i];
            const u64 kbit = u64{1} << (c_idx & 63u);
            if ((kword & kbit) == 0ull || compact[c_idx] != new_val) {
                kword |= kbit;
                compact[c_idx] = new_val;
                dirty_mask |= static_cast<u16>(1u << (start_slot + i));
            }
        }
    } else {
        for (u32 i = 0; i < count; ++i) {
            const u32 c_idx = c_base + i;
            const u32 new_val = values[i];
            const u64 kbit = u64{1} << (c_idx & 63u);
            if ((kword & kbit) == 0ull || compact[c_idx] != new_val) {
                kword |= kbit;
                compact[c_idx] = new_val;
                dirty_mask |= static_cast<u16>(1u << (start_slot + i));
            }
        }
        if (SpanDeltaCompactEnabled() && SpanDeltaBitsetV2Enabled()) [[likely]] {
            delta->RecordCompactRangeFast(c_base, values, count);
        } else {
            for (u32 i = 0; i < count; ++i) {
                delta->RecordWrite(base_word + start_slot + i, values[i], true);
            }
        }
    }
    if (dirty_mask != 0u) {
        if (dst.dirty_lines != nullptr) {
            const u32 l0 = c_base >> 4;
            const u32 l1 = (c_base + count - 1u) >> 4;
            (*dst.dirty_lines)[l0 >> 6] |= (1ull << (l0 & 63u));
            if (l1 != l0) {
                (*dst.dirty_lines)[l1 >> 6] |= (1ull << (l1 & 63u));
            }
        }
        if (dst.dirty_flags != nullptr) {
            *dst.dirty_flags |= is_vs ? DirtyFlags::kVsUd : DirtyFlags::kPsUd;
        }
        if (is_vs) {
            if (dst.dirty_vs_ud_slots != nullptr) {
                *dst.dirty_vs_ud_slots |= dirty_mask;
            }
        } else {
            if (dst.dirty_ps_ud_slots != nullptr) {
                *dst.dirty_ps_ud_slots |= dirty_mask;
            }
        }
    }
}

void WriteRegWordBatchView(HookDirectStateView& dst, u32 first_word, u32 count, const u32* values,
                           bool record_delta, bool from_shader_setter = false) noexcept {
    if (count == 0 || first_word >= Gcn::Regs::NumRegs) {
        return;
    }
    count = std::min(count, Gcn::Regs::NumRegs - first_word);
    const bool fast_write = HookDirectFastWriteEnabled();
    if (fast_write && GameVkHotpathV2Enabled()) [[likely]] {
        // Early Fast path 1: VS/PS UserData before subpage/table setup.
        if (first_word >= 0x2C0Cu && first_word + count <= 0x2C1Cu) {
            WriteUserDataFastView(dst, false, first_word - 0x2C0Cu, count, values, record_delta);
            return;
        }
        if (first_word >= 0x2C4Cu && first_word + count <= 0x2C5Cu) {
            WriteUserDataFastView(dst, true, first_word - 0x2C4Cu, count, values, record_delta);
            return;
        }
    }
    const bool hotpath_opt = GameVkHotpathOptEnabled();
    const u32 first_subpage = first_word >> Gcn::kSubPageShift;
    const bool same_subpage = first_subpage == ((first_word + count - 1u) >> Gcn::kSubPageShift);
    const u32 single_c_base = same_subpage ? Gcn::kSubPageBase[first_subpage] : 0u;
    const u32 single_c_first =
        (same_subpage && single_c_base >= Gcn::kCompactShGfxBase)
            ? (single_c_base + (first_word & Gcn::kSubPageMask))
            : 0u;
    if (fast_write) [[likely]] {
        // Fast path 1: VS/PS UserData (never in kSnapshotRanges, contiguous compact page).
        if (first_word >= 0x2C0Cu && first_word + count <= 0x2C1Cu) {
            WriteUserDataFastView(dst, false, first_word - 0x2C0Cu, count, values, record_delta);
            return;
        }
        if (first_word >= 0x2C4Cu && first_word + count <= 0x2C5Cu) {
            WriteUserDataFastView(dst, true, first_word - 0x2C4Cu, count, values, record_delta);
            return;
        }
        // Fast path 2: unchanged known register write(s) (skip all env/table/dirty_lines work).
        if (hotpath_opt && same_subpage && count <= 16u &&
            single_c_base >= Gcn::kCompactShGfxBase) {
            const u64 need_mask = ((u64{1} << count) - 1ull) << (single_c_first & 63u);
            if ((dst.known.pages[single_c_first >> 6] & need_mask) == need_mask) {
                const u32* const compact = dst.shadow.CompactData();
                bool all_same = true;
                for (u32 i = 0; i < count; ++i) {
                    if (compact[single_c_first + i] != values[i]) {
                        all_same = false;
                        break;
                    }
                }
                if (all_same) {
                    SpanDeltaTracker* const delta = record_delta ? dst.delta : nullptr;
                    if (delta != nullptr) {
                        const bool bitset_v2 =
                            SpanDeltaCompactEnabled() && SpanDeltaBitsetV2Enabled() &&
                            ((single_c_first & 63u) + count <= 64u) &&
                            !(first_word <= BbCp::Reg::VgtDmaBaseHi &&
                              first_word + count > BbCp::Reg::VgtDmaBaseHi) &&
                            !(first_word <= BbCp::Reg::CpStrmoutCntl &&
                              first_word + count > BbCp::Reg::CpStrmoutCntl);
                        if (bitset_v2) [[likely]] {
                            delta->RecordCompactRangeFast(single_c_first, values, count);
                            for (u32 i = 0; i < count; ++i) {
                                if (kRegDirtyInfoTable.entries[single_c_first + i].IsTargetHint()) {
                                    delta->NoteTargetHintReg();
                                    break;
                                }
                            }
                        } else {
                            for (u32 i = 0; i < count; ++i) {
                                delta->RecordWrite(first_word + i, values[i], true);
                                if (kRegDirtyInfoTable.entries[single_c_first + i].IsTargetHint()) {
                                    delta->NoteTargetHintReg();
                                }
                            }
                        }
                    }
                    return;
                }
            }
        } else if (count == 1u && single_c_base >= Gcn::kCompactShGfxBase) {
            const u64 kbit = u64{1} << (single_c_first & 63u);
            if ((dst.known.pages[single_c_first >> 6] & kbit) != 0ull &&
                dst.shadow.CompactData()[single_c_first] == values[0]) {
                SpanDeltaTracker* const delta = record_delta ? dst.delta : nullptr;
                if (delta != nullptr) {
                    if (SpanDeltaCompactEnabled() && SpanDeltaBitsetV2Enabled() &&
                        first_word != BbCp::Reg::VgtDmaBaseHi &&
                        first_word != BbCp::Reg::CpStrmoutCntl) [[likely]] {
                        delta->RecordCompactSingleFast(single_c_first, values[0]);
                    } else {
                        delta->RecordWrite(first_word, values[0], true);
                    }
                    if (kRegDirtyInfoTable.entries[single_c_first].IsTargetHint()) {
                        delta->NoteTargetHintReg();
                    }
                }
                return;
            }
        }
    }
    const bool mask_statics = StaticsMaskEnabled();
    const bool dyn_tmask = TmaskInPassActive();
    const bool dyn_topo = DynamicTopologyEnabled();
    const bool aux_stages = dst.shadow.stage_enable.hs_en || dst.shadow.stage_enable.gs_en ||
                            dst.shadow.stage_enable.es_en || dst.shadow.stage_enable.ls_en;
    const bool track_dirty = dst.dirty_flags != nullptr && dst.dirty_vs_ud_slots != nullptr &&
                             dst.dirty_ps_ud_slots != nullptr;
    const bool reg_table_fast = RegTableFastEnabled();
    if (dst.dirty_lines != nullptr && (!hotpath_opt || !reg_table_fast)) {
        u32 rem = count;
        u32 cur = first_word;
        while (rem != 0u) {
            const u32 sub_off = cur & Gcn::kSubPageMask;
            const u32 chunk = std::min(rem, Gcn::kSubPageWords - sub_off);
            const u32 c_base = Gcn::kSubPageBase[cur >> Gcn::kSubPageShift];
            if (c_base >= Gcn::kCompactShGfxBase) {
                const u32 c_first = c_base + sub_off;
                const u32 c_last = c_first + chunk - 1u;
                for (u32 line = c_first >> 4; line <= (c_last >> 4); ++line) {
                    (*dst.dirty_lines)[line >> 6] |= (1ull << (line & 63u));
                }
            }
            cur += chunk;
            rem -= chunk;
        }
    }
    if (reg_table_fast) {
        // Single-pass update: shadow, known bitmask, snapshot/static/dynamic/program versions,
        // per-slot dirty masks, and open-span delta recording via O(1) kRegDirtyInfoTable.
        bool seed_changed = false;
        bool static_reg_changed = false;
        bool non_prog_static_changed = false;
        bool dynamic_reg_changed = false;
        bool pass_scale_changed = false;
        u32 local_dirty = 0u;
        u16 local_vs_ud = 0u;
        u16 local_ps_ud = 0u;
        u32* const compact = dst.shadow.CompactData();
        SpanDeltaTracker* const delta = record_delta ? dst.delta : nullptr;
        const bool fast_subpage_idx =
            hotpath_opt && same_subpage && single_c_base >= Gcn::kCompactShGfxBase;
        const bool hoist_delta =
            delta != nullptr && fast_subpage_idx && SpanDeltaCompactEnabled() &&
            SpanDeltaBitsetV2Enabled() && count <= 64u &&
            ((single_c_first & 63u) + count <= 64u) &&
            !(first_word <= BbCp::Reg::VgtDmaBaseHi &&
              first_word + count > BbCp::Reg::VgtDmaBaseHi) &&
            !(first_word <= BbCp::Reg::CpStrmoutCntl &&
              first_word + count > BbCp::Reg::CpStrmoutCntl);
        bool saw_target_hint = false;
        u32 mod_c_min = ~0u;
        u32 mod_c_max = 0u;
        for (u32 i = 0; i < count; ++i) {
            const u32 word = first_word + i;
            const u32 new_val = values[i];
            const u32 c_idx =
                fast_subpage_idx ? (single_c_first + i) : Gcn::CompactRegIndex(word);
            if (!fast_subpage_idx && c_idx < Gcn::kCompactShGfxBase) {
                if (delta != nullptr) {
                    delta->RecordWrite(word, new_val, true);
                }
                continue;
            }
            const u32 old_val = compact[c_idx];
            const u64 kbit = u64{1} << (c_idx & 63u);
            u64& kword = dst.known.pages[c_idx >> 6];
            const bool was_known = (kword & kbit) != 0;
            const RegDirtyInfo info = kRegDirtyInfoTable.entries[c_idx];
            const bool val_changed = (old_val != new_val);
            const bool db_ctl_kept_pass =
                word == 0xA000u && was_known && DbCtlFilterEnabled() &&
                DbRenderControlKeepsPass(old_val, new_val);

            auto accum_word_dirty = [&](bool static_dirty) noexcept {
                u32 d = info.dirty_flags;
                if (info.InSnapshot()) {
                    if (info.HasStaticMask() && was_known && !static_dirty) {
                        d = (d & ~DirtyFlags::kStaticRegs) | DirtyFlags::kDynamicRegs;
                    } else if (word == 0xA08Eu && dyn_tmask) {
                        d = (d & ~(DirtyFlags::kStaticRegs | DirtyFlags::kPassTargets)) |
                            DirtyFlags::kDynamicRegs;
                    } else if (db_ctl_kept_pass) {
                        d &= ~DirtyFlags::kPassTargets;
                    }
                }
                local_dirty |= d;
                if (info.IsVsUd()) {
                    local_vs_ud |= u16(1u << info.ud_slot);
                } else if (info.IsPsUd()) {
                    local_ps_ud |= u16(1u << info.ud_slot);
                }
            };

            if (!was_known) {
                kword |= kbit;
                if (hotpath_opt && dst.dirty_lines != nullptr) {
                    if (fast_subpage_idx) {
                        mod_c_min = std::min(mod_c_min, c_idx);
                        mod_c_max = std::max(mod_c_max, c_idx);
                    } else {
                        const u32 line = c_idx >> 4;
                        (*dst.dirty_lines)[line >> 6] |= (1ull << (line & 63u));
                    }
                }
                bool first_is_static = false;
                if (info.InSnapshot()) {
                    dst.written_snapshot_words.push_back(word);
                    seed_changed = true;
                    if (info.HasStaticMask() &&
                        StaticSeedWordMask(word, mask_statics, false, false, false, false,
                                           dyn_tmask) != 0) {
                        static_reg_changed = true;
                        non_prog_static_changed = true;
                        first_is_static = true;
                    } else {
                        dynamic_reg_changed = true;
                    }
                    if (word == 0xC242u && dyn_topo) {
                        dynamic_reg_changed = true;
                    }
                }
                accum_word_dirty(first_is_static);
            }
            if (val_changed) {
                compact[c_idx] = new_val;
                if (hotpath_opt && was_known && dst.dirty_lines != nullptr) {
                    if (fast_subpage_idx) {
                        mod_c_min = std::min(mod_c_min, c_idx);
                        mod_c_max = std::max(mod_c_max, c_idx);
                    } else {
                        const u32 line = c_idx >> 4;
                        (*dst.dirty_lines)[line >> 6] |= (1ull << (line & 63u));
                    }
                }
                bool write_is_static = false;
                if (was_known && info.InSnapshot()) {
                    seed_changed = true;
                    if (word == 0xC242u && dyn_topo) {
                        dynamic_reg_changed = true;
                        if (!IsIntraClassPrimSwitch(Gcn::PrimitiveType(old_val),
                                                    Gcn::PrimitiveType(new_val), true,
                                                    aux_stages)) {
                            static_reg_changed = true;
                            write_is_static = true;
                        }
                    } else if (word == 0xA08Eu && dyn_tmask) {
                        dynamic_reg_changed = true;
                        const bool old_m5 =
                            std::popcount(u32(NonZeroColorTargetMask(old_val))) >= 5;
                        const bool new_m5 =
                            std::popcount(u32(NonZeroColorTargetMask(new_val))) >= 5;
                        if (old_m5 != new_m5) {
                            static_reg_changed = true;
                            write_is_static = true;
                        }
                    } else {
                        u32 smask = 0u;
                        if (info.HasStaticMask()) {
                            const auto& caps = GetDynamicDeviceCaps();
                            smask = StaticSeedWordMask(
                                word, mask_statics, StaticsExtEnabled(),
                                caps.dynamic_depth_clip_negative_one_to_one,
                                caps.dynamic_depth_clip_enable, caps.dynamic_depth_clamp_enable,
                                dyn_tmask);
                        }
                        if (smask != 0 && ((old_val & smask) != (new_val & smask))) {
                            static_reg_changed = true;
                            write_is_static = true;
                        } else {
                            dynamic_reg_changed = true;
                        }
                    }
                }
                if (was_known) {
                    accum_word_dirty(write_is_static);
                } else if (write_is_static) {
                    local_dirty |= DirtyFlags::kStaticRegs;
                }
                if (write_is_static && !from_shader_setter) {
                    non_prog_static_changed = true;
                    if (dst.shader_reg_override_mask != nullptr) {
                        *dst.shader_reg_override_mask |= ShaderOwnedStaticStageMask(word);
                    }
                }
                if (info.IsStageEn()) {
                    seed_changed = true;
                    static_reg_changed = true;
                    non_prog_static_changed = true;
                } else if (info.IsPgmLo() ||
                           (info.IsPgmHi() && ((old_val & 0xFFu) != (new_val & 0xFFu)))) {
                    seed_changed = true;
                }
            }
            if ((!was_known || val_changed) &&
                (word == 0xA08Eu || word == 0xA202u || word == 0xA204u || word == 0xA206u ||
                 (word >= 0xA10Fu && word <= 0xA114u))) {
                pass_scale_changed = true;
            }
            if (hoist_delta) {
                if (info.IsTargetHint()) {
                    saw_target_hint = true;
                }
            } else if (delta != nullptr) {
                delta->RecordWrite(word, new_val, true);
                if (info.IsTargetHint()) {
                    delta->NoteTargetHintReg();
                }
            }
        }
        if (hoist_delta) {
            delta->RecordCompactRangeFast(single_c_first, values, count);
            if (saw_target_hint) {
                delta->NoteTargetHintReg();
            }
        }
        if (hotpath_opt && fast_subpage_idx && mod_c_min <= mod_c_max &&
            dst.dirty_lines != nullptr) {
            for (u32 line = mod_c_min >> 4; line <= (mod_c_max >> 4); ++line) {
                (*dst.dirty_lines)[line >> 6] |= (1ull << (line & 63u));
            }
        }
        if (seed_changed) {
            ++dst.seed_version;
        }
        if ((pass_scale_changed || (local_dirty & DirtyFlags::kPassTargets) != 0u) &&
            dst.pass_scale_version != nullptr) {
            ++*dst.pass_scale_version;
        }
        if (static_reg_changed) {
            ++dst.static_regs_version;
            local_dirty |= DirtyFlags::kStaticRegs;
        }
        if (non_prog_static_changed && dst.non_program_static_version != nullptr) {
            ++*dst.non_program_static_version;
        }
        if (dynamic_reg_changed) {
            ++dst.dynamic_version;
        }
        if (track_dirty) {
            *dst.dirty_flags |= local_dirty;
            *dst.dirty_vs_ud_slots |= local_vs_ud;
            *dst.dirty_ps_ud_slots |= local_ps_ud;
        }
        return;
    }
    const auto& caps = GetDynamicDeviceCaps();
    bool seed_changed = false;
    bool static_reg_changed = false;
    bool dynamic_reg_changed = false;
    bool db_ctl_kept_pass = false;
    for (u32 i = 0; i < count; ++i) {
        const u32 word = first_word + i;
        const u32 old_val = dst.shadow.reg_array[word];
        const u32 new_val = values[i];
        const bool was_known = (dst.known[word / 64] & (u64{1} << (word % 64))) != 0;
        if (word == 0xA000u && was_known && DbCtlFilterEnabled() &&
            DbRenderControlKeepsPass(old_val, new_val)) {
            db_ctl_kept_pass = true;
        }
        if (old_val != new_val) {
            if (InSnapshotRanges(word)) {
                seed_changed = true;
                if (word == 0xC242u && dyn_topo) {
                    dynamic_reg_changed = true;
                    if (!IsIntraClassPrimSwitch(Gcn::PrimitiveType(old_val),
                                                Gcn::PrimitiveType(new_val), true, aux_stages)) {
                        static_reg_changed = true;
                    }
                } else if (word == 0xA08Eu && dyn_tmask) {
                    dynamic_reg_changed = true;
                    const bool old_m5 =
                        std::popcount(u32(NonZeroColorTargetMask(old_val))) >= 5;
                    const bool new_m5 =
                        std::popcount(u32(NonZeroColorTargetMask(new_val))) >= 5;
                    if (old_m5 != new_m5) {
                        static_reg_changed = true;
                    }
                } else {
                    const u32 smask = StaticSeedWordMask(
                        word, mask_statics, StaticsExtEnabled(),
                        caps.dynamic_depth_clip_negative_one_to_one,
                        caps.dynamic_depth_clip_enable, caps.dynamic_depth_clamp_enable,
                        dyn_tmask);
                    if (smask != 0 && ((old_val & smask) != (new_val & smask))) {
                        static_reg_changed = true;
                    } else {
                        dynamic_reg_changed = true;
                    }
                }
            }
            NoteProgramChange(word, old_val, new_val, seed_changed, static_reg_changed);
            if (track_dirty) {
                AccumulateRegDirty(kRegDirtyInfoTable[word], *dst.dirty_flags,
                                   *dst.dirty_vs_ud_slots, *dst.dirty_ps_ud_slots);
            }
            dst.shadow.reg_array[word] = new_val;
        }
    }
    if (seed_changed) {
        ++dst.seed_version;
        if (dst.pass_scale_version != nullptr) {
            ++*dst.pass_scale_version;
        }
    }
    if (static_reg_changed) {
        ++dst.static_regs_version;
        if (!from_shader_setter) {
            if (dst.non_program_static_version != nullptr) {
                ++*dst.non_program_static_version;
            }
            if (dst.shader_reg_override_mask != nullptr) {
                for (u32 i = 0; i < count; ++i) {
                    *dst.shader_reg_override_mask |= ShaderOwnedStaticStageMask(first_word + i);
                }
            }
        }
        if (dst.dirty_flags != nullptr) {
            *dst.dirty_flags |= DirtyFlags::kStaticRegs;
        }
    }
    if (dynamic_reg_changed) {
        ++dst.dynamic_version;
    }
    MarkKnownView(dst, first_word, count, true, dyn_tmask, db_ctl_kept_pass);
    if (record_delta && dst.delta != nullptr) {
        for (u32 i = 0; i < count; ++i) {
            const u32 word = first_word + i;
            dst.delta->RecordWrite(word, values[i], true);
            if (IsTargetHintReg(word)) {
                dst.delta->NoteTargetHintReg();
            }
        }
    }
}

void ApplyPm4PacketToHookDirect(HookDirectStream& hd, const u32* packet, u32 body_words) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    u64 checksum = 0;
    const u64 old_vs = hd.shadow.vs_program.Address<u64>();
    const u64 old_ps = hd.shadow.ps_program.Address<u64>();
    const u64 old_hs = hd.shadow.hs_program.Address<u64>();
    const u64 old_gs = hd.shadow.gs_program.Address<u64>();
    const u64 old_es = hd.shadow.es_program.Address<u64>();
    const u64 old_ls = hd.shadow.ls_program.Address<u64>();
    const u32 old_stage_en = hd.shadow.stage_enable.raw;
    bool seed_changed = op == BbCp::Op::ClearState;
    bool static_reg_changed = op == BbCp::Op::ClearState;
    bool dynamic_reg_changed = op == BbCp::Op::ClearState;
    bool db_ctl_kept_pass = false;
    const bool mask_statics = StaticsMaskEnabled();
    const bool dyn_tmask = TmaskInPassActive();
    const bool dyn_topo = DynamicTopologyEnabled();
    const bool aux_stages = hd.shadow.stage_enable.hs_en || hd.shadow.stage_enable.gs_en ||
                            hd.shadow.stage_enable.es_en || hd.shadow.stage_enable.ls_en;
    const auto& caps = GetDynamicDeviceCaps();
    const auto note_seed_words = [&](u32 first, u32 count, const u32* values) {
        if (first >= Gcn::Regs::NumRegs) {
            return;
        }
        count = std::min(count, Gcn::Regs::NumRegs - first);
        for (u32 i = 0; i < count; ++i) {
            const u32 word = first + i;
            const u32 old_val = hd.shadow.reg_array[word];
            const u32 new_val = values[i];
            const bool was_known = (hd.known[word / 64] & (u64{1} << (word % 64))) != 0;
            if (word == 0xA000u && was_known && DbCtlFilterEnabled() &&
                DbRenderControlKeepsPass(old_val, new_val)) {
                db_ctl_kept_pass = true;
            }
            if (InSnapshotRanges(word) && old_val != new_val) {
                seed_changed = true;
                if (word == 0xC242u && dyn_topo) {
                    dynamic_reg_changed = true;
                    if (!IsIntraClassPrimSwitch(Gcn::PrimitiveType(old_val),
                                                Gcn::PrimitiveType(new_val), true, aux_stages)) {
                        static_reg_changed = true;
                    }
                    continue;
                }
                if (word == 0xA08Eu && dyn_tmask) {
                    dynamic_reg_changed = true;
                    const bool old_m5 =
                        std::popcount(u32(NonZeroColorTargetMask(old_val))) >= 5;
                    const bool new_m5 =
                        std::popcount(u32(NonZeroColorTargetMask(new_val))) >= 5;
                    if (old_m5 != new_m5) {
                        static_reg_changed = true;
                    }
                    continue;
                }
                const u32 smask = StaticSeedWordMask(
                    word, mask_statics, StaticsExtEnabled(),
                    caps.dynamic_depth_clip_negative_one_to_one,
                    caps.dynamic_depth_clip_enable, caps.dynamic_depth_clamp_enable,
                    dyn_tmask);
                if (smask != 0 && ((old_val & smask) != (new_val & smask))) {
                    static_reg_changed = true;
                } else {
                    dynamic_reg_changed = true;
                }
            }
        }
    };
    switch (op) {
    case BbCp::Op::SetConfigReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Config + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    case BbCp::Op::SetContextReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Context + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Uconfig + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    default:
        break;
    }
    BbCp::CommandProcessor::ApplyGraphicsRegisterPacket(hd.shadow, packet, checksum, nullptr,
                                                        nullptr, false, 0);
    if (old_stage_en != hd.shadow.stage_enable.raw) {
        seed_changed = true;
        static_reg_changed = true;
    }
    if (old_vs != hd.shadow.vs_program.Address<u64>() ||
        old_ps != hd.shadow.ps_program.Address<u64>() ||
        old_hs != hd.shadow.hs_program.Address<u64>() ||
        old_gs != hd.shadow.gs_program.Address<u64>() ||
        old_es != hd.shadow.es_program.Address<u64>() ||
        old_ls != hd.shadow.ls_program.Address<u64>()) {
        seed_changed = true;
    }
    if (seed_changed) {
        ++hd.seed_version;
    }
    if (static_reg_changed) {
        ++hd.static_regs_version;
        ++hd.non_program_static_version;
        hd.shader_reg_override_mask |= 0x3u;
        hd.dirty_flags |= DirtyFlags::kStaticRegs;
    }
    if (dynamic_reg_changed) {
        ++hd.dynamic_version;
    }
    const u32* body = packet + 1;
    switch (op) {
    case BbCp::Op::ClearState:
        hd.clear_state_seen = true;
        hd.shadow_lost = false;
        hd.dirty_flags = DirtyFlags::kAll;
        hd.dirty_vs_ud_slots = 0xFFFFu;
        hd.dirty_ps_ud_slots = 0xFFFFu;
        hd.known.fill(~0ull);
        break;
    case BbCp::Op::SetConfigReg:
        if (body_words >= 1) {
            MarkKnownHd(hd, BbCp::Bank::Config + (body[0] & 0xFFFF), body_words - 1, true,
                        dyn_tmask, db_ctl_kept_pass);
        }
        break;
    case BbCp::Op::SetContextReg:
        if (body_words >= 1) {
            MarkKnownHd(hd, BbCp::Bank::Context + (body[0] & 0xFFFF), body_words - 1, true,
                        dyn_tmask, db_ctl_kept_pass);
        }
        break;
    case BbCp::Op::SetShReg:
        if (body_words > 1 && (body[0] & 0xFFFF) < 0x200) {
            const u32 count = std::min(body_words - 1, 0x200u - (body[0] & 0xFFFF));
            MarkKnownHd(hd, BbCp::Bank::Sh + (body[0] & 0xFFFF), count, true, dyn_tmask, false);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        if (body_words >= 1) {
            MarkKnownHd(hd, BbCp::Bank::Uconfig + (body[0] & 0xFFFF), body_words - 1, true,
                        dyn_tmask, false);
        }
        break;
    case BbCp::Op::IndexType:
        MarkKnownHd(hd, BbCp::Reg::VgtDmaIndexType, 1);
        break;
    case BbCp::Op::NumInstances:
        MarkKnownHd(hd, BbCp::Reg::VgtNumInstances, 1);
        break;
    case BbCp::Op::IndexBase:
        MarkKnownHd(hd, BbCp::Reg::VgtDmaBaseHi, 2);
        break;
    case BbCp::Op::IndexBufferSize:
        MarkKnownHd(hd, BbCp::Reg::VgtNumIndices, 1);
        break;
    case BbCp::Op::DrawIndex2:
        MarkKnownHd(hd, BbCp::Reg::VgtDmaMaxSize, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtDmaBase, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtDmaBaseHi, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtNumIndices, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtDrawInitiator, 1);
        break;
    case BbCp::Op::DrawIndexOffset2:
        MarkKnownHd(hd, BbCp::Reg::VgtDmaMaxSize, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtNumIndices, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtDrawInitiator, 1);
        break;
    case BbCp::Op::DrawIndexAuto:
        MarkKnownHd(hd, BbCp::Reg::VgtNumIndices, 1);
        MarkKnownHd(hd, BbCp::Reg::VgtDrawInitiator, 1);
        break;
    default:
        break;
    }
}

void WalkPm4Gap(HookDirectStream& hd, u64 from, u64 to) noexcept {
    if (from == 0 || to <= from || (to - from) > (64u << 20)) {
        return;
    }
    const u32* at = reinterpret_cast<const u32*>(from);
    const u32* stop = reinterpret_cast<const u32*>(to);
    u64 packets = 0;
    while (at < stop) {
        u32 body_words = 0;
        const PacketClass cls = ClassifyPacket(at, stop, body_words);
        if (cls == PacketClass::Filler) {
            ++at;
            continue;
        }
        if (cls == PacketClass::Packet) {
            const BbCp::Op op = BbCp::Header{at[0]}.Opcode();
            if (op == BbCp::Op::Nop && body_words >= 1u && at[1] == kReplacedPm4Magic) {
                at += 1 + body_words;
                continue;
            }
            if (op == BbCp::Op::IndirectBuffer || op == BbCp::Op::CondExec) {
                hd.shadow_lost = true;
                g_hd_uncovered_ops.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            if (HookDirectVerify()) {
                u32 reg_off = 0;
                if ((op == BbCp::Op::SetContextReg || op == BbCp::Op::SetShReg ||
                     op == BbCp::Op::SetUconfigReg || op == BbCp::Op::SetConfigReg) &&
                    body_words >= 1) {
                    reg_off = at[1] & 0xFFFFu;
                }
                RecordGapHist(hd.last_hook_id, u32(op), reg_off, (1u + body_words) * 4u);
            }
            ApplyPm4PacketToHookDirect(hd, at, body_words);
            ++packets;
            at += 1 + body_words;
            continue;
        }
        hd.shadow_lost = true;
        g_hd_uncovered_ops.fetch_add(1, std::memory_order_relaxed);
        break;
    }
    g_hd_gap_bytes.fetch_add(to - from, std::memory_order_relaxed);
    if (packets != 0) {
        g_hd_gap_packets.fetch_add(packets, std::memory_order_relaxed);
    }
}

bool CheckRolloverAndBegin(HookDirectStream& hd, const DcbStream* ref_stream, u64 beginptr,
                           u64 endptr, u64 cmdptr, u32 packet_bytes, u32 hook_id) noexcept {
    SyncHookDirectTo(hd, ref_stream, beginptr, endptr, cmdptr);
    hd.last_hook_id = hook_id;
    hd.last_hook_cmdptr = cmdptr;
    if (packet_bytes == 0) {
        // Variable/unknown packet size: leave expected_next_cmdptr at cmdptr so the next hook
        // walks only this 1 packet [cmdptr, next_cmdptr) instead of resetting to beginptr.
        hd.expected_next_cmdptr = cmdptr;
        return false;
    }
    if (cmdptr == 0 || (endptr != 0 && cmdptr + packet_bytes > endptr)) {
        // Chunk rollover (reserveCallback) will move cmdptr to a new chunk; let the next hook
        // walk the rollover packet from the new beginptr.
        hd.expected_next_cmdptr = 0;
        return false;
    }
    return true;
}

void FinishHookPacket(HookDirectStream& hd, u64 cmdptr, u32 packet_bytes) noexcept {
    hd.expected_next_cmdptr = cmdptr + packet_bytes;
    g_hd_covered_bytes.fetch_add(packet_bytes, std::memory_order_relaxed);
}

u32 StageUserDataBase(u32 stage) noexcept {
    // Gnm::ShaderStage: 1=Ps (0x2C0C), 2=Vs (0x2C4C), 3=Gs (0x2C8C), 4=Es (0x2CCC),
    // 5=Hs (0x2D0C), 6=Ls (0x2D4C). 0=Cs (>= 0x200, compute).
    if (stage < 1 || stage > 6) {
        return 0;
    }
    return 0x2C0Cu + (stage - 1u) * 0x40u;
}

} // namespace

namespace {
std::atomic<int> g_hd_mode_override{-1};
std::atomic<int> g_hd_dedup_draw_override{-1};
std::atomic<int> g_hd_skip_noop_rt_override{-1};
std::atomic<int> g_dirty_fastpath_override{-1};
std::atomic<int> g_hd_auto_fallback_override{-1};
std::atomic<bool> g_hook_direct_auto_disabled{false};
std::atomic<bool> g_hd_auto_fallback_warned{false};
std::atomic<int32_t*> g_hd_enabled_flag_ptr{nullptr};
} // namespace

void SetHookDirectModeForTest(int override_mode) noexcept {
    g_hd_mode_override.store(override_mode, std::memory_order_relaxed);
}

HookDirectMode ParseHookDirectModeForTest() noexcept {
    return ParseHookDirectMode();
}

HookDirectMode GetHookDirectMode() noexcept {
    const int ov = g_hd_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov == 1 ? HookDirectMode::On : (ov == 2 ? HookDirectMode::Verify : HookDirectMode::Off);
    }
    static const HookDirectMode mode = ParseHookDirectMode();
    return mode;
}

bool HookDirectEnabled() noexcept {
    if (g_hook_direct_auto_disabled.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }
    if (g_hd_mode_override.load(std::memory_order_relaxed) >= 0) {
        return GetHookDirectMode() != HookDirectMode::Off;
    }
    static const bool on = Enabled() && GetHookDirectMode() != HookDirectMode::Off;
    return on;
}

bool HookDirectVerify() noexcept {
    if (g_hd_mode_override.load(std::memory_order_relaxed) >= 0) {
        return GetHookDirectMode() == HookDirectMode::Verify;
    }
    static const bool verify = Enabled() && GetHookDirectMode() == HookDirectMode::Verify;
    return verify;
}

bool HookDirectOn() noexcept {
    if (g_hook_direct_auto_disabled.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }
    if (g_hd_mode_override.load(std::memory_order_relaxed) >= 0) {
        return GetHookDirectMode() == HookDirectMode::On;
    }
    static const bool direct_on = Enabled() && GetHookDirectMode() == HookDirectMode::On;
    return direct_on;
}

bool HookDirectAutoFallbackEnabled() noexcept {
    const int ov = g_hd_auto_fallback_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !::bb_env_off("BB_HOOK_DIRECT_AUTO_FALLBACK");
    return on;
}

void SetHookDirectAutoFallbackForTest(int override_mode) noexcept {
    g_hd_auto_fallback_override.store(override_mode, std::memory_order_relaxed);
}

bool HookDirectAutoDisabled() noexcept {
    return g_hook_direct_auto_disabled.load(std::memory_order_acquire);
}

void RegisterHookDirectEnabledFlagPtr(int32_t* flag_ptr) noexcept {
    g_hd_enabled_flag_ptr.store(flag_ptr, std::memory_order_release);
}

void TriggerHookDirectAutoFallback(const char* reason, u64 detail_a, u64 detail_b) noexcept {
    if (!HookDirectAutoFallbackEnabled()) {
        return;
    }
    g_hook_direct_auto_disabled.store(true, std::memory_order_release);
    if (int32_t* const p = g_hd_enabled_flag_ptr.load(std::memory_order_acquire); p != nullptr) {
        std::atomic_ref<int32_t>{*p}.store(0, std::memory_order_release);
    }
    if (!g_hd_auto_fallback_warned.exchange(true, std::memory_order_relaxed)) {
        std::printf("Game VK direct: disabling HookDirect (%s, %#llx / %#llx); "
                    "falling back to PM4 WalkTo for this session\n",
                    reason != nullptr ? reason : "unknown",
                    static_cast<unsigned long long>(detail_a),
                    static_cast<unsigned long long>(detail_b));
    }
}

void ResetHookDirectAutoFallbackForTest() noexcept {
    g_hook_direct_auto_disabled.store(false, std::memory_order_release);
    g_hd_auto_fallback_warned.store(false, std::memory_order_release);
}

bool HookDirectDedupDrawEnabled() noexcept {
    const int ov = g_hd_dedup_draw_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !::bb_env_off("BB_HOOK_DIRECT_DEDUP_DRAW");
    return on;
}

void SetHookDirectDedupDrawForTest(int override_mode) noexcept {
    g_hd_dedup_draw_override.store(override_mode, std::memory_order_relaxed);
}

bool SkipNoopRtCloseEnabled() noexcept {
    const int ov = g_hd_skip_noop_rt_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !::bb_env_off("BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE");
    return on;
}

void SetSkipNoopRtCloseForTest(int override_mode) noexcept {
    g_hd_skip_noop_rt_override.store(override_mode, std::memory_order_relaxed);
}

bool DirtyFastPathEnabled() noexcept {
    const int ov = g_dirty_fastpath_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !::bb_env_off("BB_GAME_VK_DIRTY_FASTPATH");
    return on;
}

void SetDirtyFastPathForTest(int override_mode) noexcept {
    g_dirty_fastpath_override.store(override_mode, std::memory_order_relaxed);
}

void NoteHookDirectCoveredBytes(u64 bytes) noexcept {
    g_hd_covered_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

void NoteHookDirectGapBytes(u64 bytes, u32 packets) noexcept {
    g_hd_gap_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (packets != 0) {
        g_hd_gap_packets.fetch_add(packets, std::memory_order_relaxed);
    }
}

void NoteHookDirectDraw(bool direct) noexcept {
    if (direct) {
        g_hd_direct_draws.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_hd_fallback_draws.fetch_add(1, std::memory_order_relaxed);
    }
}

void AddHookDirectBatchStats(u64 covered_bytes, u64 gap_bytes, u64 gap_packets,
                             u64 direct_draws, u64 fallback_draws) noexcept {
    if (covered_bytes != 0) {
        g_hd_covered_bytes.fetch_add(covered_bytes, std::memory_order_relaxed);
    }
    if (gap_bytes != 0) {
        g_hd_gap_bytes.fetch_add(gap_bytes, std::memory_order_relaxed);
    }
    if (gap_packets != 0) {
        g_hd_gap_packets.fetch_add(gap_packets, std::memory_order_relaxed);
    }
    if (direct_draws != 0) {
        g_hd_direct_draws.fetch_add(direct_draws, std::memory_order_relaxed);
    }
    if (fallback_draws != 0) {
        g_hd_fallback_draws.fetch_add(fallback_draws, std::memory_order_relaxed);
    }
    if (HookDirectOn() && HookDirectAutoFallbackEnabled()) {
        const u64 direct = g_hd_direct_draws.load(std::memory_order_relaxed);
        const u64 fallback = g_hd_fallback_draws.load(std::memory_order_relaxed);
        const u64 total_draws = direct + fallback;
        if (total_draws >= 256u && fallback * 2u > total_draws) {
            TriggerHookDirectAutoFallback("PM4-gap draws > 50%", fallback, total_draws);
        } else {
            const u64 covered = g_hd_covered_bytes.load(std::memory_order_relaxed);
            const u64 gap = g_hd_gap_bytes.load(std::memory_order_relaxed);
            const u64 total_bytes = covered + gap;
            if (total_bytes >= (256ull * 1024ull) && gap * 2u > total_bytes) {
                TriggerHookDirectAutoFallback("PM4-gap bytes > 50%", gap, total_bytes);
            }
        }
    }
}

HookDirectStats GetHookDirectStats() noexcept {
    return {
        g_hd_direct_draws.load(std::memory_order_relaxed),
        g_hd_fallback_draws.load(std::memory_order_relaxed),
        g_hd_covered_bytes.load(std::memory_order_relaxed),
        g_hd_gap_bytes.load(std::memory_order_relaxed),
        g_hd_gap_packets.load(std::memory_order_relaxed),
        g_hd_uncovered_ops.load(std::memory_order_relaxed),
        g_hd_verify_checks.load(std::memory_order_relaxed),
        g_hd_verify_mismatches.load(std::memory_order_relaxed),
        g_hd_verify_field_mismatches.load(std::memory_order_relaxed),
    };
}

void ResetHookDirectCountersForTest() noexcept {
    g_hd_direct_draws.store(0, std::memory_order_relaxed);
    g_hd_fallback_draws.store(0, std::memory_order_relaxed);
    g_hd_covered_bytes.store(0, std::memory_order_relaxed);
    g_hd_gap_bytes.store(0, std::memory_order_relaxed);
    g_hd_gap_packets.store(0, std::memory_order_relaxed);
    g_hd_uncovered_ops.store(0, std::memory_order_relaxed);
    g_hd_verify_checks.store(0, std::memory_order_relaxed);
    g_hd_verify_mismatches.store(0, std::memory_order_relaxed);
    g_hd_verify_field_mismatches.store(0, std::memory_order_relaxed);
    g_hd_verify_print_budget.store(0, std::memory_order_relaxed);
    for (GapHistSlot& s : g_gap_hist) {
        s.key.store(0, std::memory_order_relaxed);
        s.bytes.store(0, std::memory_order_relaxed);
        s.pkts.store(0, std::memory_order_relaxed);
    }
    for (FbHistSlot& s : g_fb_hist) {
        s.hook_id.store(0, std::memory_order_relaxed);
        s.draws.store(0, std::memory_order_relaxed);
    }
}

void ReportHookDirect() noexcept {
    if (!HookDirectEnabled() && !HookDirectAutoDisabled()) {
        return;
    }
    const HookDirectStats s = GetHookDirectStats();
    const u64 total_draws = s.direct_draws + s.fallback_draws;
    const double draw_cov = total_draws ? (100.0 * double(s.direct_draws) / double(total_draws))
                                        : 0.0;
    const u64 total_bytes = s.covered_bytes + s.gap_bytes;
    const double byte_cov = total_bytes ? (100.0 * double(s.covered_bytes) / double(total_bytes))
                                        : 0.0;
    std::printf("Game VK direct hook-direct (%s): draws %llu direct / %llu fallback (%.2f%%), "
                "bytes %llu covered / %llu gap (%.2f%%, %llu gap pkts), "
                "verify checks %llu, mismatches %llu (fields %llu)\n",
                HookDirectVerify() ? "verify" : (HookDirectAutoDisabled() ? "auto-fallback" : "on"),
                static_cast<unsigned long long>(s.direct_draws),
                static_cast<unsigned long long>(s.fallback_draws), draw_cov,
                static_cast<unsigned long long>(s.covered_bytes),
                static_cast<unsigned long long>(s.gap_bytes), byte_cov,
                static_cast<unsigned long long>(s.gap_packets),
                static_cast<unsigned long long>(s.verify_checks),
                static_cast<unsigned long long>(s.verify_mismatches),
                static_cast<unsigned long long>(s.verify_field_mismatches));
    if (HookDirectVerify() && s.gap_packets != 0) {
        struct Entry {
            u64 key;
            u64 bytes;
            u64 pkts;
        };
        std::array<Entry, kGapHistSlots> entries{};
        u32 n = 0;
        for (const GapHistSlot& slot : g_gap_hist) {
            const u64 k = slot.key.load(std::memory_order_relaxed);
            const u64 b = slot.bytes.load(std::memory_order_relaxed);
            if (k != 0 && b != 0) {
                entries[n++] = {k, b, slot.pkts.load(std::memory_order_relaxed)};
            }
        }
        std::sort(entries.begin(), entries.begin() + n,
                  [](const Entry& a, const Entry& b) { return a.bytes > b.bytes; });
        const u32 top = std::min(n, 20u);
        for (u32 i = 0; i < top; ++i) {
            const u32 hook_id = u32(entries[i].key >> 32);
            const u32 op = u32(entries[i].key) & 0xFFFFu;
            std::printf("  gap[%u]: last_hook=0x%x op=0x%02x bytes=%llu pkts=%llu\n",
                        i, hook_id, op, static_cast<unsigned long long>(entries[i].bytes),
                        static_cast<unsigned long long>(entries[i].pkts));
        }
    }
    if (HookDirectVerify() && s.fallback_draws != 0) {
        struct FbEntry {
            u32 hook_id;
            u64 draws;
        };
        std::array<FbEntry, kFbHistSlots> fb{};
        u32 n = 0;
        for (const FbHistSlot& slot : g_fb_hist) {
            const u32 id = slot.hook_id.load(std::memory_order_relaxed);
            const u64 d = slot.draws.load(std::memory_order_relaxed);
            if (d != 0) {
                fb[n++] = {id, d};
            }
        }
        std::sort(fb.begin(), fb.begin() + n,
                  [](const FbEntry& a, const FbEntry& b) { return a.draws > b.draws; });
        const u32 top = std::min(n, 12u);
        for (u32 i = 0; i < top; ++i) {
            std::printf("  fb_draw[%u]: last_hook=0x%x draws=%llu\n", i, fb[i].hook_id,
                        static_cast<unsigned long long>(fb[i].draws));
        }
    }
}

void ResetHookDirectFromStream(HookDirectStream& hd, const DcbStream& ref_stream, u64 beginptr,
                               u64 endptr, u64 cmdptr) noexcept {
    if (HookDirectOn()) {
        return;
    }
    hd.shadow = ref_stream.shadow;
    hd.known = ref_stream.known;
    hd.written_snapshot_words = ref_stream.written_snapshot_words;
    hd.seed_version = ref_stream.seed_version;
    hd.static_regs_version = ref_stream.static_regs_version;
    hd.non_program_static_version = ref_stream.non_program_static_version;
    hd.shader_reg_override_mask = ref_stream.shader_reg_override_mask;
    hd.dynamic_version = ref_stream.dynamic_version;
    hd.dirty_flags = ref_stream.dirty_flags;
    hd.clear_state_seen = ref_stream.clear_state_seen;
    hd.predicated = false;
    hd.shadow_lost = ref_stream.walk_lost;
    hd.initialized = true;
    hd.walk_begin = beginptr;
    hd.walk_end = endptr;
    hd.expected_next_cmdptr =
        ref_stream.walk_cursor != 0
            ? ref_stream.walk_cursor
            : ((beginptr != 0 && beginptr <= cmdptr) ? beginptr : cmdptr);
    hd.delta.Clear();
}

bool SyncHookDirectTo(HookDirectStream& hd, const DcbStream* ref_stream, u64 beginptr, u64 endptr,
                      u64 cmdptr) noexcept {
    if (!hd.initialized) {
        if (ref_stream != nullptr) {
            ResetHookDirectFromStream(hd, *ref_stream, beginptr, endptr, cmdptr);
        } else {
            hd.shadow.SetDefaults();
            hd.known.fill(0);
            hd.written_snapshot_words.clear();
            hd.dirty_flags = DirtyFlags::kAll;
            hd.dirty_vs_ud_slots = 0xFFFFu;
            hd.dirty_ps_ud_slots = 0xFFFFu;
            hd.shadow_lost = false;
            hd.initialized = true;
            hd.walk_begin = beginptr;
            hd.walk_end = endptr;
            hd.expected_next_cmdptr = (beginptr != 0 && beginptr <= cmdptr) ? beginptr : cmdptr;
        }
    }
    if (cmdptr == 0) {
        return false;
    }
    if ((beginptr != 0 && hd.walk_begin != beginptr) || hd.expected_next_cmdptr == 0 ||
        cmdptr < hd.expected_next_cmdptr) {
        const bool chunk_reset =
            (beginptr != 0 && hd.walk_begin != beginptr) || hd.expected_next_cmdptr == 0;
        hd.walk_begin = beginptr;
        hd.walk_end = endptr;
        if (chunk_reset && beginptr != 0 && cmdptr > beginptr) {
            // Walk any prefix packets in the new chunk before `cmdptr` so HookDirect does not
            // drop writes emitted between chunk start and the first observed hook/draw.
            WalkPm4Gap(hd, beginptr, cmdptr);
        }
        hd.expected_next_cmdptr = cmdptr;
        return false;
    }
    if (endptr > hd.walk_end) {
        hd.walk_end = endptr;
    }
    if (cmdptr > hd.expected_next_cmdptr) {
        WalkPm4Gap(hd, hd.expected_next_cmdptr, cmdptr);
        hd.expected_next_cmdptr = cmdptr;
        return false;
    }
    return true;
}

void ApplyHookWriteReg(HookDirectStateView& dst, u32 reg_word, u32 value) noexcept {
    WriteRegWordBatchView(dst, reg_word, 1, &value, true);
}

void ApplyHookWriteRegRange(HookDirectStateView& dst, u32 first_word, u32 count,
                            const u32* values) noexcept {
    if (values != nullptr && count != 0) {
        WriteRegWordBatchView(dst, first_word, count, values, true);
    }
}

void ApplyHookWriteUserData(HookDirectStateView& dst, u32 stage, u32 start_slot, u32 count,
                            const u32* values, u32 hook_id) noexcept {
    if (hook_id == 0x1075000u) { // dcb.setPsShaderUsage: SPI_PS_INPUT_CNTL_0..31 (0xA191)
        if (values != nullptr && count != 0 && count <= 32u) {
            WriteRegWordBatchView(dst, 0xA191u, count, values, true);
        }
        return;
    }
    if (stage == 0u) { // Cs stage: COMPUTE_USER_DATA_0..15 at 0x2E40..0x2E4F
        if (values != nullptr && count != 0 && start_slot < 16 && start_slot + count <= 16) {
            for (u32 i = 0; i < count; ++i) {
                dst.shadow.reg_array[0x2E40u + start_slot + i] = values[i];
                if (dst.delta != nullptr) {
                    dst.delta->RecordWrite(0x2E40u + start_slot + i, values[i], true);
                }
            }
        }
        return;
    }
    const u32 base = StageUserDataBase(stage);
    if (base != 0 && values != nullptr && count != 0 && start_slot < 16 &&
        start_slot + count <= 16) {
        WriteRegWordBatchView(dst, base + start_slot, count, values, true);
    }
}

[[nodiscard]] inline bool HookDirectFastBatchEnabled() noexcept {
    static const bool on = !bb_env_off("BB_HOOK_DIRECT_FAST_BATCH");
    return on;
}

void ApplyHookSetVsShader(HookDirectStateView& dst, const u32* vs_regs, u32 modifier,
                          bool update) noexcept {
    if (vs_regs != nullptr && vs_regs[1] == 0u) {
        const bool fast_batch = HookDirectFastBatchEnabled();
        const u64 old_vs = update ? dst.shadow.vs_program.Address<u64>() : 0ull;
        const u32 rsrc1 = modifier == 0 ? vs_regs[2] : (vs_regs[2] & 0xFCFFFC3Fu) | modifier;
        if (fast_batch) {
            const u32 pgm_rsrc[4] = {vs_regs[0], 0u, rsrc1, vs_regs[3]};
            WriteRegWordBatchView(dst, 0x2C48u, 4, pgm_rsrc, true, true);
        } else {
            const u32 pgm[2] = {vs_regs[0], 0u};
            WriteRegWordBatchView(dst, 0x2C48u, 2, pgm, true, true);
            const u32 rsrc[2] = {rsrc1, vs_regs[3]};
            WriteRegWordBatchView(dst, 0x2C4Au, 2, rsrc, true, true);
        }
        if (!update) {
            if (dst.shader_reg_override_mask != nullptr &&
                (*dst.shader_reg_override_mask & 1u) != 0u) {
                if (dst.non_program_static_version != nullptr) {
                    ++*dst.non_program_static_version;
                }
                *dst.shader_reg_override_mask &= ~u8(1u);
            }
            WriteRegWordBatchView(dst, 0xA207u, 1, &vs_regs[6], true, true); // PA_CL_VS_OUT_CNTL
            WriteRegWordBatchView(dst, 0xA1B1u, 1, &vs_regs[4], true, true); // SPI_VS_OUT_CONFIG
            WriteRegWordBatchView(dst, 0xA1C3u, 1, &vs_regs[5], true, true); // SPI_SHADER_POS_FORMAT
        } else if (dst.shadow.vs_program.Address<u64>() != old_vs &&
                   dst.non_program_static_version != nullptr) {
            ++*dst.non_program_static_version;
        }
    }
}

void ApplyHookSetEmbeddedVsShader(HookDirectStateView& dst, const u32* vs_regs) noexcept {
    if (vs_regs != nullptr && (vs_regs[1] & ~0xFFu) == 0u) {
        if (dst.shader_reg_override_mask != nullptr && (*dst.shader_reg_override_mask & 1u) != 0u) {
            if (dst.non_program_static_version != nullptr) {
                ++*dst.non_program_static_version;
            }
            *dst.shader_reg_override_mask &= ~u8(1u);
        }
        if (HookDirectFastBatchEnabled()) {
            WriteRegWordBatchView(dst, 0x2C48u, 4, &vs_regs[0], true, true);
        } else {
            WriteRegWordBatchView(dst, 0x2C48u, 2, &vs_regs[0], true, true);
            WriteRegWordBatchView(dst, 0x2C4Au, 2, &vs_regs[2], true, true);
        }
        WriteRegWordBatchView(dst, 0xA207u, 1, &vs_regs[6], true, true); // PA_CL_VS_OUT_CNTL
        WriteRegWordBatchView(dst, 0xA1B1u, 1, &vs_regs[4], true, true); // SPI_VS_OUT_CONFIG
        WriteRegWordBatchView(dst, 0xA1C3u, 1, &vs_regs[5], true, true); // SPI_SHADER_POS_FORMAT
    }
}

void ApplyHookSetPsShader(HookDirectStateView& dst, const u32* ps_regs, bool sdk350,
                          bool update) noexcept {
    if (ps_regs == nullptr) {
        const u32 zeros[2] = {0u, 0u};
        WriteRegWordBatchView(dst, 0x2C08u, 2, zeros, true);
        if (!update) {
            const u32 z = 0u;
            WriteRegWordBatchView(dst, 0xA203u, 1, &z, true); // DB_SHADER_CONTROL
        }
        if (sdk350) {
            const u32 mask = 0xFu;
            WriteRegWordBatchView(dst, 0xA08Fu, 1, &mask, true); // CB_SHADER_MASK
        }
    } else if (ps_regs[1] == 0u) {
        const bool fast_batch = HookDirectFastBatchEnabled();
        const u64 old_ps = update ? dst.shadow.ps_program.Address<u64>() : 0ull;
        if (fast_batch) {
            const u32 pgm_rsrc[4] = {ps_regs[0], 0u, ps_regs[2], ps_regs[3]};
            WriteRegWordBatchView(dst, 0x2C08u, 4, pgm_rsrc, true, true);
        } else {
            const u32 pgm[2] = {ps_regs[0], 0u};
            WriteRegWordBatchView(dst, 0x2C08u, 2, pgm, true, true);
            WriteRegWordBatchView(dst, 0x2C0Au, 2, &ps_regs[2], true, true); // RSRC1/2
        }
        if (!update) {
            if (dst.shader_reg_override_mask != nullptr &&
                (*dst.shader_reg_override_mask & 2u) != 0u) {
                if (dst.non_program_static_version != nullptr) {
                    ++*dst.non_program_static_version;
                }
                *dst.shader_reg_override_mask &= ~u8(2u);
            }
            WriteRegWordBatchView(dst, 0xA1C4u, 2, &ps_regs[4], true, true); // SPI_SHADER_Z/COL_FORMAT
            WriteRegWordBatchView(dst, 0xA1B3u, 2, &ps_regs[6], true, true); // SPI_PS_INPUT_ENA/ADDR
            WriteRegWordBatchView(dst, 0xA1B6u, 1, &ps_regs[8], true, true); // SPI_PS_IN_CONTROL
            WriteRegWordBatchView(dst, 0xA1B8u, 1, &ps_regs[9], true, true); // SPI_BARYC_CNTL
            WriteRegWordBatchView(dst, 0xA203u, 1, &ps_regs[10], true, true); // DB_SHADER_CONTROL
            WriteRegWordBatchView(dst, 0xA08Fu, 1, &ps_regs[11], true, true); // CB_SHADER_MASK
        } else if (dst.shadow.ps_program.Address<u64>() != old_ps &&
                   dst.non_program_static_version != nullptr) {
            ++*dst.non_program_static_version;
        }
    }
}

void ApplyHookSetEmbeddedPsShader(HookDirectStateView& dst, const u32* ps_regs) noexcept {
    if (ps_regs != nullptr && (ps_regs[1] & ~0xFFu) == 0u) {
        if (dst.shader_reg_override_mask != nullptr && (*dst.shader_reg_override_mask & 2u) != 0u) {
            if (dst.non_program_static_version != nullptr) {
                ++*dst.non_program_static_version;
            }
            *dst.shader_reg_override_mask &= ~u8(2u);
        }
        if (HookDirectFastBatchEnabled()) {
            WriteRegWordBatchView(dst, 0x2C08u, 4, &ps_regs[0], true, true);
        } else {
            WriteRegWordBatchView(dst, 0x2C08u, 2, &ps_regs[0], true, true);
            WriteRegWordBatchView(dst, 0x2C0Au, 2, &ps_regs[2], true, true);
        }
        WriteRegWordBatchView(dst, 0xA1C4u, 2, &ps_regs[4], true, true); // SPI_SHADER_Z/COL_FORMAT
        WriteRegWordBatchView(dst, 0xA1B3u, 2, &ps_regs[6], true, true); // SPI_PS_INPUT_ENA/ADDR
        WriteRegWordBatchView(dst, 0xA1B6u, 1, &ps_regs[8], true, true); // SPI_PS_IN_CONTROL
        WriteRegWordBatchView(dst, 0xA1B8u, 1, &ps_regs[9], true, true); // SPI_BARYC_CNTL
        WriteRegWordBatchView(dst, 0xA203u, 1, &ps_regs[10], true, true); // DB_SHADER_CONTROL
        WriteRegWordBatchView(dst, 0xA08Fu, 1, &ps_regs[11], true, true); // CB_SHADER_MASK
    }
}

void ApplyHookSetLsShader(HookDirectStateView& dst, const u32* ls_regs, u32 modifier) noexcept {
    if (ls_regs != nullptr) {
        const u32 pgm[2] = {ls_regs[0], 0u};
        WriteRegWordBatchView(dst, 0x2D48u, 2, pgm, true);
        const u32 allowed = (modifier & 0xFFFFFC3Fu) == 0 ? 0xFFFFFC3Fu : 0xFCFFFC3Fu;
        const u32 rsrc1 = modifier == 0 ? ls_regs[2] : (ls_regs[2] & allowed) | modifier;
        const u32 rsrc[2] = {rsrc1, ls_regs[3]};
        WriteRegWordBatchView(dst, 0x2D4Au, 2, rsrc, true);
    }
}

void ApplyHookSetEsShader(HookDirectStateView& dst, const u32* es_regs, u32 modifier) noexcept {
    if (es_regs != nullptr) {
        const u32 pgm[2] = {es_regs[0], 0u};
        WriteRegWordBatchView(dst, 0x2CC8u, 2, pgm, true);
        const u32 rsrc1 = modifier == 0 ? es_regs[2] : (es_regs[2] & 0xFCFFFC3Fu) | modifier;
        const u32 rsrc[2] = {rsrc1, es_regs[3]};
        WriteRegWordBatchView(dst, 0x2CCAu, 2, rsrc, true);
    }
}

void ApplyHookSetGsShader(HookDirectStateView& dst, const u32* gs_regs, bool update) noexcept {
    if (gs_regs != nullptr && gs_regs[1] == 0u) {
        const u32 pgm[2] = {gs_regs[0], 0u};
        WriteRegWordBatchView(dst, 0x2C88u, 2, pgm, true);
        WriteRegWordBatchView(dst, 0x2C8Au, 2, &gs_regs[2], true);
        if (!update) {
            WriteRegWordBatchView(dst, 0xA2E5u, 1, &gs_regs[4], true); // VGT_STRMOUT_CONFIG
            WriteRegWordBatchView(dst, 0xA29Bu, 1, &gs_regs[5], true); // VGT_GS_OUT_PRIM_TYPE
            WriteRegWordBatchView(dst, 0xA2E4u, 1, &gs_regs[6], true); // VGT_GS_INSTANCE_CNT
        }
    }
}

void ApplyHookSetHsShader(HookDirectStateView& dst, const u32* hs_regs, u32 ls_hs_config,
                          bool update) noexcept {
    if (hs_regs != nullptr && hs_regs[1] == 0u) {
        const u32 pgm[2] = {hs_regs[0], 0u};
        WriteRegWordBatchView(dst, 0x2D08u, 2, pgm, true);
        WriteRegWordBatchView(dst, 0x2D0Au, 2, &hs_regs[2], true);
        if (!update) {
            WriteRegWordBatchView(dst, 0xA286u, 2, &hs_regs[5], true); // VGT_HOS_MAX/MIN_TESS_LEVEL
            WriteRegWordBatchView(dst, 0xA2DBu, 1, &hs_regs[4], true); // VGT_TF_PARAM
            WriteRegWordBatchView(dst, 0xA2D6u, 1, &ls_hs_config, true); // VGT_LS_HS_CONFIG
        }
    }
}

void ApplyHookSetIndexBuffer(HookDirectStateView& dst, u64 index_addr) noexcept {
    const u32 lo = u32(index_addr);
    const u32 hi = (dst.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) |
                   (u32(index_addr >> 32) & 0xFFu);
    dst.shadow.reg_array[BbCp::Reg::VgtDmaBase] = lo;
    dst.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
    MarkKnownView(dst, BbCp::Reg::VgtDmaBaseHi, 2);
    if (dst.delta != nullptr) {
        dst.delta->RecordWrite(BbCp::Reg::VgtDmaBaseHi, hi);
        dst.delta->RecordWrite(BbCp::Reg::VgtDmaBase, lo);
        dst.delta->NoteIndexBase(dst.shadow.index_base_address.Address<u64>());
    }
}

void ApplyHookSetIndexSize(HookDirectStateView& dst, u32 index_size) noexcept {
    WriteRegWordBatchView(dst, BbCp::Reg::VgtDmaIndexType, 1, &index_size, true);
    if (dst.delta != nullptr) {
        dst.delta->NoteIndexType(u32(dst.shadow.index_buffer_type.index_type));
    }
}

void ApplyHookSetNumInstances(HookDirectStateView& dst, u32 count) noexcept {
    WriteRegWordBatchView(dst, BbCp::Reg::VgtNumInstances, 1, &count, true);
    if (dst.delta != nullptr) {
        dst.delta->NoteNumInstances(dst.shadow.num_instances.NumInstances());
    }
}

void ApplyHookSetViewport(HookDirectStateView& dst, u32 vp_id, u32 dmin_bits, u32 dmax_bits,
                          const u32* scale, const u32* offset) noexcept {
    if (vp_id < 16 && scale != nullptr && offset != nullptr) {
        const u32 z[2] = {dmin_bits, dmax_bits};
        WriteRegWordBatchView(dst, 0xA0B4u + vp_id * 2u, 2, z, true);
        const u32 xform[6] = {scale[0], offset[0], scale[1], offset[1], scale[2], offset[2]};
        WriteRegWordBatchView(dst, 0xA10Fu + vp_id * 6u, 6, xform, true);
    }
}

namespace {

struct StreamExtentEntry {
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    u64 serial = 0u;
    u64 walk_begin = 0u;
    std::array<u32, 8> cb_extent{};
    u32 db_extent = 0u;
    u8 known_cb_mask = 0u;
    bool known_db = false;
};

constexpr u32 kStreamExtentSlots = 64u;
std::array<StreamExtentEntry, kStreamExtentSlots> g_stream_extents{};

[[nodiscard]] inline u32 StreamExtentSlotIdx(const DcbStream& s) noexcept {
    const u64 key = s.serial != 0u ? s.serial : reinterpret_cast<u64>(&s);
    return static_cast<u32>((key ^ (key >> 6)) & (kStreamExtentSlots - 1u));
}

} // namespace

void NoteStreamCbExtent(const DcbStream& s, u32 slot, u32 raw_extent) noexcept {
    if (slot >= 8u) {
        return;
    }
    const u64 key = s.serial != 0u ? s.serial : reinterpret_cast<u64>(&s);
    auto& e = g_stream_extents[StreamExtentSlotIdx(s)];
    while (e.lock.test_and_set(std::memory_order_acquire)) {}
    if (e.serial != key || e.walk_begin != s.walk_begin) {
        e.serial = key;
        e.walk_begin = s.walk_begin;
        e.known_cb_mask = 0u;
        e.known_db = false;
    }
    e.cb_extent[slot] = raw_extent;
    e.known_cb_mask |= static_cast<u8>(1u << slot);
    e.lock.clear(std::memory_order_release);
}

void NoteStreamDbExtent(const DcbStream& s, u32 raw_extent) noexcept {
    const u64 key = s.serial != 0u ? s.serial : reinterpret_cast<u64>(&s);
    auto& e = g_stream_extents[StreamExtentSlotIdx(s)];
    while (e.lock.test_and_set(std::memory_order_acquire)) {}
    if (e.serial != key || e.walk_begin != s.walk_begin) {
        e.serial = key;
        e.walk_begin = s.walk_begin;
        e.known_cb_mask = 0u;
        e.known_db = false;
    }
    e.db_extent = raw_extent;
    e.known_db = true;
    e.lock.clear(std::memory_order_release);
}

bool StreamCbExtentDiffers(const DcbStream& s, u32 slot, u32 raw_extent) noexcept {
    if (slot >= 8u) {
        return false;
    }
    const u64 key = s.serial != 0u ? s.serial : reinterpret_cast<u64>(&s);
    auto& e = g_stream_extents[StreamExtentSlotIdx(s)];
    while (e.lock.test_and_set(std::memory_order_acquire)) {}
    const bool diff = (e.serial == key && e.walk_begin == s.walk_begin &&
                       (e.known_cb_mask & (1u << slot)) != 0u && e.cb_extent[slot] != raw_extent);
    e.lock.clear(std::memory_order_release);
    return diff;
}

bool StreamDbExtentDiffers(const DcbStream& s, u32 raw_extent) noexcept {
    const u64 key = s.serial != 0u ? s.serial : reinterpret_cast<u64>(&s);
    auto& e = g_stream_extents[StreamExtentSlotIdx(s)];
    while (e.lock.test_and_set(std::memory_order_acquire)) {}
    const bool diff = (e.serial == key && e.walk_begin == s.walk_begin &&
                       e.known_db && e.db_extent != raw_extent);
    e.lock.clear(std::memory_order_release);
    return diff;
}

bool IsNoopSetRenderTarget(const DcbStream& s, u32 slot, const u32* target, u32 sdk) noexcept {
    if (slot >= 8u) {
        return false;
    }
    constexpr u32 kColorBase = 0xA318u;
    constexpr u32 kColorStride = 15u;
    const u32 kBytes = RenderTargetPacketBytes(target, sdk);
    if (kBytes == 12u) {
        const u32 w = kColorBase + slot * kColorStride + 4u;
        if (!s.Has(w) || s.shadow.reg_array[w] != 0u) {
            return false;
        }
        return !StreamCbExtentDiffers(s, slot, 0u);
    }
    if (kBytes == 60u) {
        const u32 first = kColorBase + slot * kColorStride;
        for (u32 i = 0; i < 11u; ++i) {
            const u32 w = first + i;
            if (!s.Has(w) || s.shadow.reg_array[w] != target[i]) {
                return false;
            }
        }
        const u32 want_ext = (sdk >= 0x04000000u) ? target[15] : target[6];
        return !StreamCbExtentDiffers(s, slot, want_ext);
    }
    return false;
}

bool IsNoopSetDepthRenderTarget(const DcbStream& s, const u32* target) noexcept {
    const bool present =
        target != nullptr && (target[3] != 0u || ((target[6] >> 11) & 0x7FFu) != 0u);
    if (!present) {
        if (!s.Has(0xA010u) || !s.Has(0xA011u) ||
            s.shadow.reg_array[0xA010u] != 0u || s.shadow.reg_array[0xA011u] != 0u) {
            return false;
        }
        return !StreamDbExtentDiffers(s, 0u);
    }
    for (u32 i = 0; i < 8u; ++i) {
        const u32 w = 0xA010u + i;
        if (!s.Has(w) || s.shadow.reg_array[w] != target[i]) {
            return false;
        }
    }
    if (!s.Has(0xA00Fu) || s.shadow.reg_array[0xA00Fu] != target[11] ||
        !s.Has(0xA002u) || s.shadow.reg_array[0xA002u] != target[8] ||
        !s.Has(0xA005u) || s.shadow.reg_array[0xA005u] != target[9] ||
        !s.Has(0xA2AFu) || s.shadow.reg_array[0xA2AFu] != target[10]) {
        return false;
    }
    return !StreamDbExtentDiffers(s, BbGnmHle::ExtractDepthRenderTargetExtent(target));
}

u32 ApplyHookSetRenderTarget(HookDirectStateView& dst, u32 slot, const u32* target,
                             u32 sdk) noexcept {
    if (slot >= 8) {
        return 0u;
    }
    constexpr u32 kColorBase = 0xA318u;
    constexpr u32 kColorStride = 15u;
    const u32 kBytes = RenderTargetPacketBytes(target, sdk);
    if (kBytes == 12u) {
        const u32 zero = 0u;
        WriteRegWordBatchView(dst, kColorBase + slot * kColorStride + 4u, 1, &zero, true);
        if (dst.delta != nullptr) {
            BbCp::ZeroCp::SpanZeroCpExtentHint ext{};
            ext.slot = static_cast<u8>(slot);
            ext.is_db = 0u;
            ext.raw_extent = 0u;
            dst.delta->NoteExtentHint(ext);
        }
        return 12u;
    }
    if (kBytes == 60u) {
        WriteRegWordBatchView(dst, kColorBase + slot * kColorStride, 11u, target, true);
        if (dst.delta != nullptr) {
            dst.delta->NoteTargetHintReg();
            BbCp::ZeroCp::SpanZeroCpExtentHint ext{};
            ext.slot = static_cast<u8>(slot);
            ext.is_db = 0u;
            ext.raw_extent = (sdk >= 0x04000000u) ? target[15] : target[6];
            dst.delta->NoteExtentHint(ext);
        }
        return 60u;
    }
    return 0u;
}

u32 ApplyHookSetDepthRenderTarget(HookDirectStateView& dst, const u32* target) noexcept {
    const bool present =
        target != nullptr && (target[3] != 0 || ((target[6] >> 11) & 0x7FFu) != 0);
    if (!present) {
        const u32 zeros[2] = {0u, 0u};
        WriteRegWordBatchView(dst, 0xA010u, 2u, zeros, true);
        if (dst.delta != nullptr) {
            BbCp::ZeroCp::SpanZeroCpExtentHint ext{};
            ext.slot = 0u;
            ext.is_db = 1u;
            ext.raw_extent = 0u;
            dst.delta->NoteExtentHint(ext);
        }
        return 24u;
    }
    WriteRegWordBatchView(dst, 0xA010u, 8u, target, true);
    WriteRegWordBatchView(dst, 0xA00Fu, 1u, &target[11], true);
    WriteRegWordBatchView(dst, 0xA002u, 1u, &target[8], true);
    WriteRegWordBatchView(dst, 0xA005u, 1u, &target[9], true);
    WriteRegWordBatchView(dst, 0xA2AFu, 1u, &target[10], true);
    if (dst.delta != nullptr) {
        dst.delta->NoteTargetHintReg();
        BbCp::ZeroCp::SpanZeroCpExtentHint ext{};
        ext.slot = 0u;
        ext.is_db = 1u;
        ext.raw_extent = BbGnmHle::ExtractDepthRenderTargetExtent(target);
        dst.delta->NoteExtentHint(ext);
    }
    return 96u;
}

void ApplyHookClearState(HookDirectStateView& dst) noexcept {
    dst.shadow.SetDefaults();
    if (dst.dirty_lines != nullptr) {
        *dst.dirty_lines = {0ull, 0ull};
    }
    dst.known.fill(~0ull);
    if (dst.dirty_flags != nullptr) {
        *dst.dirty_flags = DirtyFlags::kAll;
    }
    if (dst.dirty_vs_ud_slots != nullptr) {
        *dst.dirty_vs_ud_slots = 0xFFFFu;
    }
    if (dst.dirty_ps_ud_slots != nullptr) {
        *dst.dirty_ps_ud_slots = 0xFFFFu;
    }
    dst.clear_state_seen = true;
    ++dst.seed_version;
    if (dst.pass_scale_version != nullptr) {
        ++*dst.pass_scale_version;
    }
    ++dst.static_regs_version;
    if (dst.non_program_static_version != nullptr) {
        ++*dst.non_program_static_version;
    }
    if (dst.shader_reg_override_mask != nullptr) {
        *dst.shader_reg_override_mask = 0u;
    }
    ++dst.dynamic_version;
}

void ApplyHookInitState(HookDirectStateView& dst, BbCp::GnmDirect::InitStateKind kind) noexcept {
    using Kind = BbCp::GnmDirect::InitStateKind;
    ApplyHookClearState(dst);

    const auto w1 = [&](u32 reg, u32 val) { WriteRegWordBatchView(dst, reg, 1, &val, false); };

    if (kind == Kind::Context) {
        w1(BbCp::Reg::VgtNumInstances, 1u);
        w1(0xA102u, 0u);        // VGT_INDX_OFFSET
        w1(0xA202u, 0xCC0010u); // CB_COLOR_CONTROL
        return;
    }

    // RasterDefaults (shared by HwBase, Hw175, Hw200, Hw350, Context400).
    w1(0xA2F9u, 0x2Du);
    w1(0xA282u, 8u);
    w1(0xA280u, 0x80008u);
    w1(0xA281u, 0xFFFF0000u);
    w1(0xA204u, 0u);
    w1(0xA206u, 0x43Fu);
    w1(0xA083u, 0xFFFFu);
    w1(0xA317u, 0x10u);
    w1(0xA2FAu, 0x3F800000u);
    w1(0xA2FCu, 0x3F800000u);
    w1(0xA2FBu, 0x3F800000u);
    w1(0xA2FDu, 0x3F800000u);
    w1(0xA202u, 0xCC0010u);
    w1(0xA30Eu, 0xFFFFFFFFu);
    w1(0xA30Fu, 0xFFFFFFFFu);
    w1(BbCp::Reg::VgtNumInstances, 1u);

    // ShaderLimits (Hw* only; Context400 does not touch SH RSRC3).
    if (kind == Kind::HwBase || kind == Kind::Hw175) {
        w1(0x2C07u, 0x1FFu);
        w1(0x2C46u, 0x1FFu);
        w1(0x2C87u, 0x1FFu);
        w1(0x2CC7u, 0x1FFu);
        w1(0x2D07u, 0u);
        w1(0x2D47u, 0x1FFu);
    } else if (kind == Kind::Hw200 || kind == Kind::Hw350) {
        w1(0x2C07u, 0x1701FFu);
        w1(0x2C46u, 0x1701FDu);
        w1(0x2C87u, 0x1701FFu);
        w1(0x2CC7u, 0x1701FDu);
        w1(0x2D07u, 0x17u);
        w1(0x2D47u, 0x1701FDu);
        w1(0x2C47u, 0x1Cu);
    }

    // VertexHead.
    w1(0xA1B1u, 2u);
    w1(0xA101u, 0u);
    w1(0xA100u, 0xFFFFFFFFu);
    w1(0xA103u, 0u);
    w1(0xA284u, 0u);
    w1(0xA290u, 0u);
    w1(0xA2AEu, 0u);

    if (kind == Kind::Hw350 || kind == Kind::Context400) {
        w1(0xA102u, 0u); // IndexOffset
    }

    // ModeControl.
    w1(0xA292u, 0u);
    w1(0xA293u, kind == Kind::HwBase ? 0x6000000u : 0x6020000u);

    // VertexTail.
    w1(0xA2F8u, 0u);
    w1(0xA2DEu, 0x1E9u);
    const u32 gs_es[3] = {0x100u, 0x100u, 4u};
    WriteRegWordBatchView(dst, 0xA295u, 3, gs_es, false);

    if (kind != Kind::Context400) {
        w1(0xC200u, 0xE0000000u); // GRBM_GFX_INDEX Broadcast
    }
    if (kind == Kind::Hw350 || kind == Kind::Context400) {
        w1(0xA2AAu, 0xFFu); // IA_MULTI_VGT_PARAM
    }
}

void HookDirectWriteReg(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                        u32 packet_bytes, u32 reg_word, u32 value, const DcbStream* ref_stream,
                        u32 hook_id) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes, hook_id)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookWriteReg(dst, reg_word, value);
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectWriteRegRange(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                             u32 packet_bytes, u32 first_word, u32 count, const u32* values,
                             const DcbStream* ref_stream, u32 hook_id) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes, hook_id)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookWriteRegRange(dst, first_word, count, values);
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectWriteUserData(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                             u32 packet_bytes, u32 stage, u32 start_slot, u32 count,
                             const u32* values, const DcbStream* ref_stream,
                             u32 hook_id) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes, hook_id)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookWriteUserData(dst, stage, start_slot, count, values, hook_id);
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectSetVsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* vs_regs, u32 modifier, bool update,
                           const DcbStream* ref_stream) noexcept {
    const u32 kBytes = VsShaderPacketBytes(vs_regs, modifier);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1075480u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetVsShader(dst, vs_regs, modifier, update);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetEmbeddedVsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                                   const u32* vs_regs, const DcbStream* ref_stream) noexcept {
    const u32 kBytes = EmbeddedVsShaderPacketBytes(vs_regs);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1075481u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetEmbeddedVsShader(dst, vs_regs);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetPsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* ps_regs, bool update, bool sdk350, u32 packet_bytes,
                           const DcbStream* ref_stream) noexcept {
    const u32 kBytes = PsShaderPacketBytes(ps_regs, packet_bytes);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10753C0u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetPsShader(dst, ps_regs, sdk350, update);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetEmbeddedPsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                                   const u32* ps_regs, u32 packet_bytes,
                                   const DcbStream* ref_stream) noexcept {
    const u32 kBytes = EmbeddedPsShaderPacketBytes(ps_regs, packet_bytes);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10753C1u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetEmbeddedPsShader(dst, ps_regs);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetLsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* ls_regs, u32 modifier,
                           const DcbStream* ref_stream) noexcept {
    const u32 kBytes = LsShaderPacketBytes(ls_regs, modifier);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10757D0u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetLsShader(dst, ls_regs, modifier);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetEsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* es_regs, u32 modifier,
                           const DcbStream* ref_stream) noexcept {
    const u32 kBytes = EsShaderPacketBytes(es_regs, modifier);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1075560u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetEsShader(dst, es_regs, modifier);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetHsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* hs_regs, u32 ls_hs_config, bool update,
                           const DcbStream* ref_stream, bool has_exact_config) noexcept {
    if (!has_exact_config) {
        // 3rd arg of `dcb.setHsShader` is `HullStateConstants*` (varies across SDKs); leave
        // `expected_next_cmdptr` at `cmdptr` so `sceGnmSetHsShader` (or gap walk) handles it.
        CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, 0u, 0x10755D0u);
        return;
    }
    const u32 kBytes = HsShaderPacketBytes(hs_regs);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10755D0u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetHsShader(dst, hs_regs, ls_hs_config, update);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetGsShader(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                           const u32* gs_regs, bool update,
                           const DcbStream* ref_stream) noexcept {
    const u32 kBytes = GsShaderPacketBytes(gs_regs);
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1075600u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetGsShader(dst, gs_regs, update);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetIndexBuffer(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                              u64 index_addr, const DcbStream* ref_stream) noexcept {
    constexpr u32 kBytes = 3u * 4u;
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10752C0u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetIndexBuffer(dst, index_addr);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetIndexSize(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                            u32 index_size, const DcbStream* ref_stream) noexcept {
    constexpr u32 kBytes = 2u * 4u;
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1075270u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetIndexSize(dst, index_size);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetNumInstances(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                               u32 count, const DcbStream* ref_stream) noexcept {
    constexpr u32 kBytes = 2u * 4u;
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1075370u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetNumInstances(dst, count);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetViewport(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr, u32 vp_id,
                           u32 dmin_bits, u32 dmax_bits, const u32* scale, const u32* offset,
                           const DcbStream* ref_stream) noexcept {
    constexpr u32 kBytes = 12u * 4u;
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10765E0u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetViewport(dst, vp_id, dmin_bits, dmax_bits, scale, offset);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetRenderTarget(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                               u32 slot, const u32* target, u32 sdk,
                               const DcbStream* ref_stream) noexcept {
    const u32 kBytes = RenderTargetPacketBytes(target, sdk);
    if (kBytes == 0u ||
        !CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10738B0u)) {
        if (kBytes == 0u) {
            SyncHookDirectTo(hd, ref_stream, beginptr, endptr, cmdptr);
            hd.last_hook_id = 0x10738B0u;
            hd.last_hook_cmdptr = cmdptr;
            hd.expected_next_cmdptr = cmdptr;
        }
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetRenderTarget(dst, slot, target, sdk);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetDepthRenderTarget(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                                    const u32* target, const DcbStream* ref_stream) noexcept {
    const bool present =
        target != nullptr && (target[3] != 0 || ((target[6] >> 11) & 0x7FFu) != 0);
    const u32 kBytes = present ? 96u : 24u;
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x10739B0u)) {
        return;
    }
    HookDirectStateView dst = MakeView(hd);
    ApplyHookSetDepthRenderTarget(dst, target);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectSetPredication(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                              u32 pred_op, const DcbStream* ref_stream) noexcept {
    constexpr u32 kBytes = 3u * 4u;
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, kBytes, 0x1077570u)) {
        return;
    }
    hd.predicated = (pred_op != 0);
    FinishHookPacket(hd, cmdptr, kBytes);
}

void HookDirectClearState(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                          u32 packet_bytes, const DcbStream* ref_stream) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes,
                               0x10728D0u)) {
        return;
    }
    hd.delta.Clear();
    HookDirectStateView dst = MakeView(hd);
    dst.delta = nullptr;
    ApplyHookClearState(dst);
    hd.shadow_lost = false;
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectInitState(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                         u32 packet_bytes, BbCp::GnmDirect::InitStateKind kind,
                         const DcbStream* ref_stream, u32 hook_id) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes, hook_id)) {
        return;
    }
    hd.delta.Clear();
    HookDirectStateView dst = MakeView(hd);
    dst.delta = nullptr;
    ApplyHookInitState(dst, kind);
    hd.shadow_lost = false;
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectAdvanceRaw(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                          u32 packet_bytes, const DcbStream* ref_stream, u32 hook_id) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes, hook_id)) {
        return;
    }
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectNoteDraw(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr, u32 method,
                        u32 count, u64 index_addr, u32 packet_bytes,
                        const DcbStream* ref_stream) noexcept {
    if (!CheckRolloverAndBegin(hd, ref_stream, beginptr, endptr, cmdptr, packet_bytes,
                               0x1074360u + method)) {
        return;
    }
    hd.shadow.num_indices = count;
    hd.shadow.reg_array[BbCp::Reg::VgtDrawInitiator] = (method == 1u) ? 2u : 0u;
    MarkKnownHd(hd, BbCp::Reg::VgtNumIndices, 1);
    MarkKnownHd(hd, BbCp::Reg::VgtDrawInitiator, 1);
    if (method != 1u) {
        hd.shadow.reg_array[BbCp::Reg::VgtDmaMaxSize] = count;
        MarkKnownHd(hd, BbCp::Reg::VgtDmaMaxSize, 1);
    }
    if (method == 0u) { // drawIndex embeds index_base_address in DRAW_INDEX_2
        const u32 lo = u32(index_addr);
        const u32 hi = (hd.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) |
                       (u32(index_addr >> 32) & 0xFFu);
        hd.shadow.reg_array[BbCp::Reg::VgtDmaBase] = lo;
        hd.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
        MarkKnownHd(hd, BbCp::Reg::VgtDmaBaseHi, 2);
    }
    FinishHookPacket(hd, cmdptr, packet_bytes);
}

void HookDirectNoteDrawInline(HookDirectStream& hd, u64 beginptr, u64 endptr, u64 cmdptr,
                              u32 inline_nop_dwords, u32 count, u64 inline_ib_addr,
                              const DcbStream* ref_stream) noexcept {
    SyncHookDirectTo(hd, ref_stream, beginptr, endptr, cmdptr);
    hd.last_hook_id = 0x10740A0u;
    hd.last_hook_cmdptr = cmdptr;
    if (inline_nop_dwords < 2u || inline_ib_addr == 0 || inline_nop_dwords > 16386u) {
        hd.expected_next_cmdptr = cmdptr;
        return;
    }
    // `0x10740a0` checks `(endptr - cmdptr) >= (inline_dwords + 10) * 4 = (inline_nop_dwords + 8) * 4`
    // before writing the `inline_nop_dwords`-dword NOP and 6-dword `DRAW_INDEX_2`.
    const u32 reserve_bytes = (inline_nop_dwords + 8u) * 4u;
    const u32 advance_bytes = (inline_nop_dwords + 6u) * 4u;
    if (cmdptr == 0 || (endptr != 0 && cmdptr + reserve_bytes > endptr)) {
        hd.expected_next_cmdptr = 0;
        return;
    }
    hd.shadow.num_indices = count;
    hd.shadow.reg_array[BbCp::Reg::VgtDmaMaxSize] = count;
    const u32 lo = u32(inline_ib_addr);
    const u32 hi = (hd.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) |
                   (u32(inline_ib_addr >> 32) & 0xFFu);
    hd.shadow.reg_array[BbCp::Reg::VgtDmaBase] = lo;
    hd.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
    hd.shadow.reg_array[BbCp::Reg::VgtDrawInitiator] = 0u;
    MarkKnownHd(hd, BbCp::Reg::VgtDmaMaxSize, 1);
    MarkKnownHd(hd, BbCp::Reg::VgtDmaBaseHi, 2);
    MarkKnownHd(hd, BbCp::Reg::VgtNumIndices, 1);
    MarkKnownHd(hd, BbCp::Reg::VgtDrawInitiator, 1);
    FinishHookPacket(hd, cmdptr, advance_bytes);
}

bool VerifyHookDirectAgainstStream(HookDirectStream& hd, const DcbStream& ref_stream, u64 beginptr,
                                   u64 endptr, u64 cmdptr, bool is_draw) noexcept {
    const bool exact = SyncHookDirectTo(hd, &ref_stream, beginptr, endptr, cmdptr);
    if (is_draw) {
        if (exact) {
            g_hd_direct_draws.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_hd_fallback_draws.fetch_add(1, std::memory_order_relaxed);
            if (HookDirectVerify()) {
                RecordFbHist(hd.last_hook_id);
            }
        }
    }
    g_hd_verify_checks.fetch_add(1, std::memory_order_relaxed);

    u32 field_mismatches = 0;
    const auto check_word = [&](u32 w, const char* group) {
        const bool ref_known = ref_stream.Has(w);
        const bool hd_known = hd.Has(w);
        const u32 ref_val = ref_stream.shadow.reg_array[w];
        const u32 hd_val = hd.shadow.reg_array[w];
        if (ref_known != hd_known || (ref_known && ref_val != hd_val)) {
            ++field_mismatches;
            if (g_hd_verify_print_budget.fetch_add(1, std::memory_order_relaxed) <
                kMaxVerifyPrints) {
                std::fprintf(
                    stderr,
                    "HOOK_DIRECT verify mismatch (%s): reg 0x%04X ref=(%d,0x%08X) "
                    "hd=(%d,0x%08X) cmdptr=0x%llx last_hook=0x%x@0x%llx "
                    "ref_cur=0x%llx ref_beg=0x%llx ref_lost=%d hd_next=0x%llx hd_beg=0x%llx\n",
                    group, w, ref_known ? 1 : 0, ref_val, hd_known ? 1 : 0, hd_val,
                    static_cast<unsigned long long>(cmdptr), hd.last_hook_id,
                    static_cast<unsigned long long>(hd.last_hook_cmdptr),
                    static_cast<unsigned long long>(ref_stream.walk_cursor),
                    static_cast<unsigned long long>(ref_stream.walk_begin),
                    ref_stream.walk_lost ? 1 : 0,
                    static_cast<unsigned long long>(hd.expected_next_cmdptr),
                    static_cast<unsigned long long>(hd.walk_begin));
            }
        }
    };

    // 1. All kSnapshotRanges words.
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 w = range.first; w < range.last; ++w) {
            check_word(w, "snapshot");
        }
    }

    // 2. All graphics SH program & user-data words (PS, VS, GS, ES, HS, LS).
    for (u32 stage = 0; stage < 6; ++stage) {
        const u32 base = 0x2C08u + stage * 0x40u;
        // PGM_LO/HI/RSRC1/RSRC2 (4 words) + USER_DATA_0..15 (16 words)
        for (u32 off = 0; off < 20u; ++off) {
            check_word(base + off, "sh_stage");
        }
    }

    // 3. Index / instance / draw initiator words.
    constexpr u32 kDrawWords[] = {
        BbCp::Reg::VgtDmaBaseHi,    BbCp::Reg::VgtDmaBase,
        BbCp::Reg::VgtDmaIndexType, BbCp::Reg::VgtNumInstances,
        0xA102u /*VGT_INDX_OFFSET*/,
    };
    for (u32 w : kDrawWords) {
        check_word(w, "draw_state");
    }

    if (field_mismatches != 0) {
        g_hd_verify_mismatches.fetch_add(1, std::memory_order_relaxed);
        g_hd_verify_field_mismatches.fetch_add(field_mismatches, std::memory_order_relaxed);
        // Resync hd from ref_stream after logging so subsequent draws can still isolate new bugs.
        ResetHookDirectFromStream(hd, ref_stream, beginptr, endptr, cmdptr);
        return false;
    }
    return true;
}

} // namespace Vulkan::GameVkDirect

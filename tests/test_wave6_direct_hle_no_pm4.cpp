// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 6 Task 2 standalone unit test: Direct HLE libGnm register state without PM4 round-trip
// (`BB_GNM_HLE_DIRECT_REGS`). Verifies:
//   1. Bit-for-bit equivalence of CompactRegs across full HLE state bursts vs PM4 decoding;
//   2. Mixed HLE -> direct guest raw SET_SH_REG / SET_CONTEXT_REG writes -> draw watermark
//      fallback (`[out_pm4_fallback_begin, out_pm4_fallback_end)`), raw prefixes, and interleaved
//      raw PM4 causal ordering;
//   3. Telemetry counters (`hle_draws_zero_pm4`, `hle_draws_partial_pm4`, `hle_draws_full_pm4`,
//      `hle_pm4_dwords_skipped`), multi-draw continuity, overflow writes, DCB rollover/reset,
//      multi-threaded per-DCB isolation, and instant rollback when `BB_GNM_HLE_DIRECT_REGS=0`.

#include "gnm_lib/gnm_hle_direct_state.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

#include "shim/bb_env.h"

namespace {

using BbGnmHle::CompactRegs;
using BbGnmHle::ConsumedDirectSlice;
using BbGnmHle::GnmHleDirectState;
using BbGnmHle::GnmHleDirectStats;
using BbGnmHle::RegWrite;

int g_checks = 0;

void Check(bool ok, std::string_view msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [check #%d]: %.*s\n", g_checks,
                     static_cast<int>(msg.size()), msg.data());
        std::abort();
    }
}

void CheckEq(u64 got, u64 want, std::string_view msg) {
    ++g_checks;
    if (got != want) {
        std::fprintf(stderr, "FAIL [check #%d]: %.*s (got 0x%llx [%llu], want 0x%llx [%llu])\n",
                     g_checks, static_cast<int>(msg.size()), msg.data(),
                     static_cast<unsigned long long>(got), static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want), static_cast<unsigned long long>(want));
        std::abort();
    }
}

// PM4 Type-3 opcodes matching Sea Islands hardware & CommandProcessor::ApplyGraphicsRegisterPacket.
namespace Pm4Op {
inline constexpr u32 kNop = 0x10u;
inline constexpr u32 kIndexBase = 0x11u;
inline constexpr u32 kNumInstances = 0x2Fu;
inline constexpr u32 kIndexType = 0x2Au;
inline constexpr u32 kDrawIndex2 = 0x27u;
inline constexpr u32 kDrawIndexAuto = 0x2Du;
inline constexpr u32 kEventWrite = 0x46u;
inline constexpr u32 kSetContextReg = 0x69u;
inline constexpr u32 kSetShReg = 0x76u;
inline constexpr u32 kSetUconfigReg = 0x79u;
inline constexpr u32 kAcquireMem = 0x58u;
} // namespace Pm4Op

[[nodiscard]] constexpr u32 MakeType3(u32 op, u32 body_words) noexcept {
    return 0xC0000000u | (((body_words - 1u) & 0x3FFFu) << 16) | ((op & 0xFFu) << 8);
}

struct SimulatedGuestDcb {
    std::vector<u32> words;
    alignas(16) std::array<u8, 64> header{};

    explicit SimulatedGuestDcb(std::size_t cap_dwords = 2048u) : words(cap_dwords, 0u) {
        ResetToBuffer(words);
    }

    void ResetToBuffer(std::vector<u32>& backing) noexcept {
        const u64 b = reinterpret_cast<u64>(backing.data());
        const u64 e = reinterpret_cast<u64>(backing.data() + backing.size());
        std::memcpy(header.data() + 0x00u, &b, sizeof(u64));
        std::memcpy(header.data() + 0x08u, &e, sizeof(u64));
        std::memcpy(header.data() + 0x10u, &b, sizeof(u64));
    }

    [[nodiscard]] u64 Ptr() const noexcept { return reinterpret_cast<u64>(header.data()); }

    [[nodiscard]] u64 Begin() const noexcept {
        u64 b = 0;
        std::memcpy(&b, header.data() + 0x00u, sizeof(u64));
        return b;
    }

    [[nodiscard]] u64 End() const noexcept {
        u64 e = 0;
        std::memcpy(&e, header.data() + 0x08u, sizeof(u64));
        return e;
    }

    [[nodiscard]] u64 CmdPtr() const noexcept {
        u64 c = 0;
        std::memcpy(&c, header.data() + 0x10u, sizeof(u64));
        return c;
    }

    void SetCmdPtr(u64 c) noexcept {
        std::memcpy(header.data() + 0x10u, &c, sizeof(u64));
    }

    u32* AllocDwords(u32 dwords) noexcept {
        const u64 c = CmdPtr();
        Check(c + u64(dwords) * 4u <= End(), "DCB space check");
        SetCmdPtr(c + u64(dwords) * 4u);
        return reinterpret_cast<u32*>(c);
    }

    // Raw guest PM4 helpers (bypassing libGnm HLE hooks).
    void WriteRawSetShReg(u32 sh_reg_word, const u32* vals, u32 count) noexcept {
        u32* p = AllocDwords(2u + count);
        p[0] = MakeType3(Pm4Op::kSetShReg, 1u + count);
        p[1] = (sh_reg_word - 0x2C00u) & 0xFFFFu;
        std::memcpy(p + 2, vals, count * sizeof(u32));
    }

    void WriteRawSetContextReg(u32 ctx_reg_word, const u32* vals, u32 count) noexcept {
        u32* p = AllocDwords(2u + count);
        p[0] = MakeType3(Pm4Op::kSetContextReg, 1u + count);
        p[1] = (ctx_reg_word - 0xA000u) & 0xFFFFu;
        std::memcpy(p + 2, vals, count * sizeof(u32));
    }

    void WriteRawSetUconfigReg(u32 ucfg_reg_word, const u32* vals, u32 count) noexcept {
        u32* p = AllocDwords(2u + count);
        p[0] = MakeType3(Pm4Op::kSetUconfigReg, 1u + count);
        p[1] = (ucfg_reg_word - 0xC000u) & 0xFFFFu;
        std::memcpy(p + 2, vals, count * sizeof(u32));
    }

    void WriteRawNop(u32 total_dwords, u32 payload0 = 0u) noexcept {
        Check(total_dwords >= 1u, "NOP >= 1 dword");
        u32* p = AllocDwords(total_dwords);
        if (total_dwords == 1u) {
            p[0] = 0x80000000u; // Type-2 filler
        } else {
            p[0] = MakeType3(Pm4Op::kNop, total_dwords - 1u);
            p[1] = payload0;
            for (u32 i = 2u; i < total_dwords; ++i) {
                p[i] = 0u;
            }
        }
    }

    // Simulated libGnm HLE calls: invoke GnmHleDirectState BEFORE advancing m_cmdptr, matching
    // bbport_gnm_dcb.cpp and bbport_gnm_dcb_replace.cpp.
    void HleSetShaderUserData(u32 stage, u32 start_slot, const u32* vals, u32 count,
                              bool with_sharp_hint_nop = true) noexcept {
        const u32 sh_base = (stage == 0u) ? 0x2E40u : (0x2C0Cu + (stage - 1u) * 0x40u);
        const u32 nop_dw = with_sharp_hint_nop ? 2u : 0u;
        const u32 pkt_bytes = (nop_dw + 2u + count) * 4u;
        GnmHleDirectState::OnSetShaderUserData(Ptr(), stage, start_slot, vals, count, pkt_bytes);
        if (nop_dw != 0u) {
            WriteRawNop(nop_dw, 0x68750001u);
        }
        WriteRawSetShReg(sh_base + start_slot, vals, count);
    }

    void HleSetPointerInUserData(u32 stage, u32 start_slot, u64 gpu_va) noexcept {
        const u32 sh_base = (stage == 0u) ? 0x2E40u : (0x2C0Cu + (stage - 1u) * 0x40u);
        const u32 pair[2] = {static_cast<u32>(gpu_va), static_cast<u32>(gpu_va >> 32)};
        GnmHleDirectState::OnSetPointerInUserData(Ptr(), stage, start_slot, gpu_va, 16u);
        WriteRawSetShReg(sh_base + start_slot, pair, 2u);
    }

    void HleSetVsShader(const std::array<u32, 7>& vs_regs, u32 modifier, bool update) noexcept {
        constexpr u32 kBytes = 29u * 4u;
        const u64 before = CmdPtr();
        GnmHleDirectState::OnSetVsShader(Ptr(), vs_regs.data(), modifier, update, kBytes);
        const u32 rsrc1 = (modifier == 0u) ? vs_regs[2] : ((vs_regs[2] & 0xFCFFFC3Fu) | modifier);
        const u32 pgm[2] = {vs_regs[0], 0u};
        const u32 rsrc[2] = {rsrc1, vs_regs[3]};
        WriteRawSetShReg(0x2C48u, pgm, 2u);
        WriteRawSetShReg(0x2C4Au, rsrc, 2u);
        if (!update) {
            WriteRawSetContextReg(0xA207u, &vs_regs[6], 1u);
            WriteRawSetContextReg(0xA1B1u, &vs_regs[4], 1u);
            WriteRawSetContextReg(0xA1C3u, &vs_regs[5], 1u);
        }
        const u32 used_dw = static_cast<u32>((CmdPtr() - before) / 4u);
        WriteRawNop(29u - used_dw);
        CheckEq(CmdPtr() - before, kBytes, "VS packet exact byte length");
    }

    void HleSetPsShader(const std::array<u32, 12>* ps_regs, bool update, bool sdk350) noexcept {
        constexpr u32 kBytes = 40u * 4u;
        const u64 before = CmdPtr();
        GnmHleDirectState::OnSetPsShader(Ptr(), ps_regs ? ps_regs->data() : nullptr, update,
                                         sdk350, kBytes);
        if (ps_regs == nullptr) {
            const u32 zeros[2] = {0u, 0u};
            WriteRawSetShReg(0x2C08u, zeros, 2u);
            if (!update) {
                const u32 z = 0u;
                WriteRawSetContextReg(0xA203u, &z, 1u);
            }
            if (sdk350) {
                const u32 m = 0xFu;
                WriteRawSetContextReg(0xA08Fu, &m, 1u);
            }
        } else {
            const u32 pgm[2] = {(*ps_regs)[0], 0u};
            WriteRawSetShReg(0x2C08u, pgm, 2u);
            WriteRawSetShReg(0x2C0Au, &(*ps_regs)[2], 2u);
            if (!update) {
                WriteRawSetContextReg(0xA1C4u, &(*ps_regs)[4], 2u);
                WriteRawSetContextReg(0xA1B3u, &(*ps_regs)[6], 2u);
                WriteRawSetContextReg(0xA1B6u, &(*ps_regs)[8], 1u);
                WriteRawSetContextReg(0xA1B8u, &(*ps_regs)[9], 1u);
                WriteRawSetContextReg(0xA203u, &(*ps_regs)[10], 1u);
                WriteRawSetContextReg(0xA08Fu, &(*ps_regs)[11], 1u);
            }
        }
        const u32 used_dw = static_cast<u32>((CmdPtr() - before) / 4u);
        WriteRawNop(40u - used_dw);
        CheckEq(CmdPtr() - before, kBytes, "PS packet exact byte length");
    }

    void HleSetCsShader(const std::array<u32, 7>& cs_regs, u32 modifier = 0u) noexcept {
        constexpr u32 kBytes = 25u * 4u;
        const u64 before = CmdPtr();
        GnmHleDirectState::OnSetCsShader(Ptr(), cs_regs.data(), modifier, kBytes);
        const u32 rsrc1 = (modifier == 0u) ? cs_regs[2] : ((cs_regs[2] & 0xFFFFFC3Fu) | modifier);
        const u32 pgm[2] = {cs_regs[0], 0u};
        const u32 rsrc[2] = {rsrc1, cs_regs[3]};
        WriteRawSetShReg(0x2E0Cu, pgm, 2u);
        WriteRawSetShReg(0x2E12u, rsrc, 2u);
        WriteRawSetShReg(0x2E07u, &cs_regs[4], 3u);
        const u32 used_dw = static_cast<u32>((CmdPtr() - before) / 4u);
        WriteRawNop(25u - used_dw);
        CheckEq(CmdPtr() - before, kBytes, "CS packet exact byte length");
    }

    void HleSetEsShader(const std::array<u32, 4>& es_regs, u32 modifier) noexcept {
        constexpr u32 kBytes = 20u * 4u;
        const u64 before = CmdPtr();
        GnmHleDirectState::OnSetEsShader(Ptr(), es_regs.data(), modifier, kBytes);
        const u32 rsrc1 = (modifier == 0u) ? es_regs[2] : ((es_regs[2] & 0xFCFFFC3Fu) | modifier);
        const u32 pgm[2] = {es_regs[0], 0u};
        const u32 rsrc[2] = {rsrc1, es_regs[3]};
        WriteRawSetShReg(0x2CC8u, pgm, 2u);
        WriteRawSetShReg(0x2CCAu, rsrc, 2u);
        const u32 used_dw = static_cast<u32>((CmdPtr() - before) / 4u);
        WriteRawNop(20u - used_dw);
        CheckEq(CmdPtr() - before, kBytes, "ES packet exact byte length");
    }

    void HleSetLsShader(const std::array<u32, 4>& ls_regs, u32 modifier) noexcept {
        constexpr u32 kBytes = 23u * 4u;
        const u64 before = CmdPtr();
        GnmHleDirectState::OnSetLsShader(Ptr(), ls_regs.data(), modifier, kBytes);
        const u32 allowed = (modifier & 0xFFFFFC3Fu) == 0u ? 0xFFFFFC3Fu : 0xFCFFFC3Fu;
        const u32 rsrc1 = (modifier == 0u) ? ls_regs[2] : ((ls_regs[2] & allowed) | modifier);
        const u32 pgm[2] = {ls_regs[0], 0u};
        const u32 rsrc[2] = {rsrc1, ls_regs[3]};
        WriteRawSetShReg(0x2D48u, pgm, 2u);
        WriteRawSetShReg(0x2D4Au, rsrc, 2u);
        const u32 used_dw = static_cast<u32>((CmdPtr() - before) / 4u);
        WriteRawNop(23u - used_dw);
        CheckEq(CmdPtr() - before, kBytes, "LS packet exact byte length");
    }

    void HleSetPsShaderUsage(const u32* table, u32 count) noexcept {
        const u32 kBytes = (2u + count) * 4u;
        GnmHleDirectState::OnSetPsShaderUsage(Ptr(), table, count, kBytes);
        WriteRawSetContextReg(0xA191u, table, count);
    }

    void HleSetPrimitiveType(u32 prim_type) noexcept {
        GnmHleDirectState::OnSetPrimitiveType(Ptr(), prim_type, 12u);
        const u32 masked = prim_type & 0x3Fu;
        WriteRawSetUconfigReg(0xC242u, &masked, 1u);
    }

    void HleSetIndexSize(u32 index_size) noexcept {
        GnmHleDirectState::OnSetIndexSize(Ptr(), index_size, 8u);
        u32* p = AllocDwords(2u);
        p[0] = MakeType3(Pm4Op::kIndexType, 1u);
        p[1] = index_size;
    }

    void HleSetIndexBuffer(u64 ib_addr) noexcept {
        GnmHleDirectState::OnSetIndexBuffer(Ptr(), ib_addr, 12u);
        u32* p = AllocDwords(3u);
        p[0] = MakeType3(Pm4Op::kIndexBase, 2u);
        p[1] = static_cast<u32>(ib_addr);
        p[2] = static_cast<u32>(ib_addr >> 32) & 0xFFu;
    }

    void HleSetNumInstances(u32 count) noexcept {
        GnmHleDirectState::OnSetNumInstances(Ptr(), count, 8u);
        u32* p = AllocDwords(2u);
        p[0] = MakeType3(Pm4Op::kNumInstances, 1u);
        p[1] = count;
    }

    void HleSetViewport(u32 vp_id, float dmin, float dmax, const std::array<float, 3>& scale_f,
                        const std::array<float, 3>& offset_f) noexcept {
        const u32 dmin_b = std::bit_cast<u32>(dmin);
        const u32 dmax_b = std::bit_cast<u32>(dmax);
        const u32 scale[3] = {std::bit_cast<u32>(scale_f[0]), std::bit_cast<u32>(scale_f[1]),
                              std::bit_cast<u32>(scale_f[2])};
        const u32 offset[3] = {std::bit_cast<u32>(offset_f[0]), std::bit_cast<u32>(offset_f[1]),
                               std::bit_cast<u32>(offset_f[2])};
        GnmHleDirectState::OnSetViewport(Ptr(), vp_id, dmin_b, dmax_b, scale, offset, 48u);
        const u32 z[2] = {dmin_b, dmax_b};
        const u32 xform[6] = {scale[0], offset[0], scale[1], offset[1], scale[2], offset[2]};
        WriteRawSetContextReg(0xA0B4u + vp_id * 2u, z, 2u);
        WriteRawSetContextReg(0xA10Fu + vp_id * 6u, xform, 6u);
    }

    void HleSetScreenScissor(s32 left, s32 top, s32 right, s32 bottom) noexcept {
        GnmHleDirectState::OnSetScreenScissor(Ptr(), left, top, right, bottom, 16u);
        const u32 pair[2] = {
            (static_cast<u32>(left) & 0xFFFFu) | ((static_cast<u32>(top) & 0xFFFFu) << 16),
            (static_cast<u32>(right) & 0xFFFFu) | ((static_cast<u32>(bottom) & 0xFFFFu) << 16),
        };
        WriteRawSetContextReg(0xA00Cu, pair, 2u);
    }

    void HleSetRenderTarget(u32 slot, const std::array<u32, 16>* rt, u32 sdk = 0x03500000u) noexcept {
        const bool active = (rt != nullptr && (*rt)[0] != 0u);
        const u32 kBytes = active ? 60u : 12u;
        GnmHleDirectState::OnSetRenderTarget(Ptr(), slot, rt ? rt->data() : nullptr, sdk, kBytes);
        if (!active) {
            const u32 zero = 0u;
            WriteRawSetContextReg(0xA318u + slot * 15u + 4u, &zero, 1u);
        } else {
            WriteRawSetContextReg(0xA318u + slot * 15u, rt->data(), 11u);
            WriteRawNop(2u, (*rt)[6]);
        }
    }

    void HleSetDepthRenderTarget(const std::array<u32, 14>* db) noexcept {
        const bool present = db != nullptr && ((*db)[3] != 0u || (((*db)[6] >> 11) & 0x7FFu) != 0u);
        const u32 kBytes = present ? 96u : 24u;
        const u64 before = CmdPtr();
        GnmHleDirectState::OnSetDepthRenderTarget(Ptr(), db ? db->data() : nullptr, kBytes);
        if (!present) {
            const u32 zeros[2] = {0u, 0u};
            WriteRawSetContextReg(0xA010u, zeros, 2u);
            WriteRawNop(2u, 0u);
        } else {
            WriteRawSetContextReg(0xA010u, db->data(), 8u);
            WriteRawSetContextReg(0xA00Fu, &(*db)[11], 1u);
            WriteRawSetContextReg(0xA002u, &(*db)[8], 1u);
            WriteRawSetContextReg(0xA005u, &(*db)[9], 1u);
            WriteRawSetContextReg(0xA2AFu, &(*db)[10], 1u);
            WriteRawNop(2u, BbGnmHle::ExtractDepthRenderTargetExtent(db->data()));
        }
        CheckEq(CmdPtr() - before, kBytes, "DB packet exact byte length");
    }

    void HleSetContextReg(u32 reg_word, u32 val) noexcept {
        GnmHleDirectState::OnSetContextReg(Ptr(), reg_word, val, 12u);
        WriteRawSetContextReg(reg_word, &val, 1u);
    }

    void HleSetContextRegPair(u32 first_word, u32 v0, u32 v1) noexcept {
        const u32 pair[2] = {v0, v1};
        GnmHleDirectState::OnSetContextRegPair(Ptr(), first_word, v0, v1, 16u);
        WriteRawSetContextReg(first_word, pair, 2u);
    }

    void HleSetContextRegRange(u32 first_word, const u32* vals, u32 count) noexcept {
        const u32 kBytes = (2u + count) * 4u;
        GnmHleDirectState::OnSetContextRegRange(Ptr(), first_word, vals, count, kBytes);
        WriteRawSetContextReg(first_word, vals, count);
    }

    void HleAdvanceNoReg(u32 dwords, bool strmout_flush = false) noexcept {
        GnmHleDirectState::OnAdvanceNoReg(Ptr(), dwords * 4u, strmout_flush);
        if (strmout_flush) {
            CheckEq(dwords, 2u, "streamout flush is 2 dwords");
            u32* p = AllocDwords(2u);
            p[0] = MakeType3(Pm4Op::kEventWrite, 1u);
            p[1] = 0x1Fu; // SoVgtStreamoutFlush
        } else {
            WriteRawNop(dwords, 0xC0FFEE00u);
        }
    }

    void EmitDrawIndex2(u32 index_count, u64 ib_addr) noexcept {
        u32* p = AllocDwords(6u);
        p[0] = MakeType3(Pm4Op::kDrawIndex2, 5u);
        p[1] = index_count;
        p[2] = static_cast<u32>(ib_addr);
        p[3] = static_cast<u32>(ib_addr >> 32) & 0xFFu;
        p[4] = index_count;
        p[5] = 0u;
    }
};

// Reference PM4 decoder matching CommandProcessor::ApplyGraphicsRegisterPacket + compute SH bank.
void DecodeReferencePm4Range(CompactRegs& regs, u64 begin_addr, u64 end_addr) noexcept {
    Check((begin_addr & 3u) == 0u && (end_addr & 3u) == 0u && begin_addr <= end_addr,
          "aligned PM4 range");
    const u32* at = reinterpret_cast<const u32*>(begin_addr);
    const u32* stop = reinterpret_cast<const u32*>(end_addr);
    while (at < stop) {
        const u32 hdr = *at;
        const u32 type = hdr >> 30;
        if (type == 2u) {
            ++at;
            continue;
        }
        CheckEq(type, 3u, "expected Type-3 PM4 header");
        const u32 body_words = ((hdr >> 16) & 0x3FFFu) + 1u;
        const u32 op = (hdr >> 8) & 0xFFu;
        Check(at + 1u + body_words <= stop, "PM4 packet fits in range");
        const u32* body = at + 1u;
        switch (op) {
        case Pm4Op::kNop:
        case Pm4Op::kAcquireMem:
            break;
        case Pm4Op::kSetContextReg: {
            const u32 first = 0xA000u + (body[0] & 0xFFFFu);
            for (u32 i = 0; i + 1u < body_words; ++i) {
                regs.reg_array[first + i] = body[1u + i];
            }
            break;
        }
        case Pm4Op::kSetShReg: {
            const u32 first = 0x2C00u + (body[0] & 0xFFFFu);
            for (u32 i = 0; i + 1u < body_words; ++i) {
                regs.reg_array[first + i] = body[1u + i];
            }
            break;
        }
        case Pm4Op::kSetUconfigReg: {
            const u32 first = 0xC000u + (body[0] & 0xFFFFu);
            for (u32 i = 0; i + 1u < body_words; ++i) {
                regs.reg_array[first + i] = body[1u + i];
            }
            break;
        }
        case Pm4Op::kIndexType:
            regs.reg_array[0xA29Fu] = body[0];
            break;
        case Pm4Op::kNumInstances:
            regs.reg_array[0xC24Du] = body[0];
            break;
        case Pm4Op::kIndexBase:
            regs.reg_array[0xA1FAu] = body[0];
            regs.reg_array[0xA1F9u] = (regs.reg_array[0xA1F9u] & ~0xFFu) | (body[1] & 0xFFu);
            break;
        case Pm4Op::kEventWrite:
            if ((body[0] & 0x3Fu) == 0x1Fu) {
                regs.reg_array[0xC03Fu] |= 1u;
            }
            break;
        case Pm4Op::kDrawIndex2:
            regs.reg_array[0xA29Eu] = body[0];
            regs.reg_array[0xA1FAu] = body[1];
            regs.reg_array[0xA1F9u] = (regs.reg_array[0xA1F9u] & ~0xFFu) | (body[2] & 0xFFu);
            regs.reg_array[0xC24Cu] = body[3];
            regs.reg_array[0xA1FCu] = body[4];
            break;
        case Pm4Op::kDrawIndexAuto:
            regs.reg_array[0xC24Cu] = body[0];
            regs.reg_array[0xA1FCu] = body[1];
            break;
        default:
            Check(false, "unexpected opcode in reference PM4 stream");
            break;
        }
        at += 1u + body_words;
    }
}

void AssertCompactRegsBitIdentical(const CompactRegs& got, const CompactRegs& want,
                                   std::string_view label) {
    if (std::memcmp(&got, &want, sizeof(CompactRegs)) != 0) {
        const u32* g = got.CompactData();
        const u32* w = want.CompactData();
        for (u32 i = 0; i < CompactRegs::CompactNumWords; ++i) {
            if (g[i] != w[i]) {
                const u32 pm4 = Gcn::CompactWordToPm4(i);
                std::fprintf(stderr,
                             "CompactRegs mismatch in %.*s at compact_idx=%u (pm4=0x%04X): "
                             "got=0x%08X want=0x%08X\n",
                             static_cast<int>(label.size()), label.data(), i, pm4, g[i], w[i]);
                break;
            }
        }
        Check(false, label);
    }
    ++g_checks;
}

// 1. Default off + clean instant rollback when BB_GNM_HLE_DIRECT_REGS=0.
void TestRollbackAndDefaultDisabled() {
    unsetenv("BB_GNM_HLE_DIRECT_REGS");
    bb_env_invalidate_cache();
    BbGnmHle::SetGnmHleDirectRegsForTest(-1);
    GnmHleDirectState::ResetAllForTest();

    Check(!BbGnmHle::GnmHleDirectRegsEnabled(), "BB_GNM_HLE_DIRECT_REGS defaults to disabled (=0)");

    BbGnmHle::SetGnmHleDirectRegsForTest(0);
    Check(!BbGnmHle::GnmHleDirectRegsEnabled(), "explicit =0 disables BB_GNM_HLE_DIRECT_REGS");

    SimulatedGuestDcb dcb;
    const std::array<u32, 4> vsharp = {0x10203040u, 0x00001080u, 0x00000400u, 0x00000004u};
    dcb.HleSetShaderUserData(2u /*VS*/, 0u, vsharp.data(), 4u);
    dcb.HleSetPrimitiveType(0x04u);

    CompactRegs regs_hle{};
    regs_hle.SetDefaults();
    CompactRegs regs_untouched = regs_hle;
    u64 fb_begin = 0, fb_end = 0;
    const bool direct_ok =
        BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), dcb.CmdPtr(), regs_hle, fb_begin, fb_end);
    Check(!direct_ok, "ConsumeDirectDelta returns false when BB_GNM_HLE_DIRECT_REGS=0");
    CheckEq(fb_begin, dcb.Begin(), "rollback returns full DCB begin");
    CheckEq(fb_end, dcb.CmdPtr(), "rollback returns full DCB end");
    AssertCompactRegsBitIdentical(regs_hle, regs_untouched, "rollback leaves CompactRegs untouched");

    const GnmHleDirectStats stats = BbGnmHle::GetGnmHleDirectStats();
    CheckEq(stats.hle_draws_zero_pm4, 0u, "zero zero-pm4 draws when disabled");
    CheckEq(stats.hle_draws_partial_pm4, 0u, "zero partial-pm4 draws when disabled");
    CheckEq(stats.hle_draws_full_pm4, 0u, "zero full-pm4 draws when disabled");
    CheckEq(stats.hle_pm4_dwords_skipped, 0u, "zero skipped dwords when disabled");
}

// 2. Full HLE sequence -> bit-for-bit CompactRegs equivalence vs full PM4 reference decoder.
void TestFullHleBitExactEquivalence() {
    BbGnmHle::SetGnmHleDirectRegsForTest(1);
    GnmHleDirectState::ResetAllForTest();
    Check(BbGnmHle::GnmHleDirectRegsEnabled(), "BB_GNM_HLE_DIRECT_REGS=1 active");

    SimulatedGuestDcb dcb;

    // Render targets (slot 0 active, slot 1 disabled) + Depth render target.
    const std::array<u32, 16> rt0 = {
        0x00450000u, 0x000000EFu, 0x00011FFFu, 0x00040504u,
        0x00010888u, 0x00000001u, (1080u << 16) | 1920u, 0x00000000u,
        0x00451000u, 0x00452000u, 0x3F800000u, 0u, 0u, 0u, 0u, 0u,
    };
    dcb.HleSetRenderTarget(0u, &rt0);
    dcb.HleSetRenderTarget(1u, nullptr);

    const std::array<u32, 14> db = {
        0x00000027u, 0x00000001u, 0x00520000u, 0x00530000u,
        0x000000EFu, 0x00011FFFu, ((135u << 11) | 239u), 0x00000000u,
        0x00000000u, 0x00540000u, 0x00000020u, 0x00000100u,
        (1080u << 16) | 1920u, 0u,
    };
    dcb.HleSetDepthRenderTarget(&db);

    // Viewport 0 & 1 + screen scissor.
    dcb.HleSetViewport(0u, 0.0f, 1.0f, {960.0f, -540.0f, 1.0f}, {960.0f, 540.0f, 0.0f});
    dcb.HleSetViewport(1u, 0.1f, 0.9f, {640.0f, -360.0f, 0.8f}, {640.0f, 360.0f, 0.1f});
    dcb.HleSetScreenScissor(0, 0, 1920, 1080);

    // VS / PS / ES / LS / CS shaders + PS input usage table.
    const std::array<u32, 7> vs_regs = {
        0x01020300u, 0x00000000u, 0x002C0085u, 0x0000001Cu,
        0x00000006u, 0x00000004u, 0x00000000u,
    };
    dcb.HleSetVsShader(vs_regs, 0x01000000u, false);

    const std::array<u32, 12> ps_regs = {
        0x02030400u, 0x00000000u, 0x002C00C9u, 0x00000018u,
        0x00000000u, 0x00000004u, 0x00000002u, 0x00000002u,
        0x00000003u, 0x00000010u, 0x00000010u, 0x0000000Fu,
    };
    dcb.HleSetPsShader(&ps_regs, false, true);

    const std::array<u32, 4> es_regs = {0x03010000u, 0u, 0x000C0041u, 0x00000008u};
    const std::array<u32, 4> ls_regs = {0x03020000u, 0u, 0x000C0042u, 0x0000000Cu};
    const std::array<u32, 7> cs_regs = {0x04050000u, 0u, 0x000C0080u, 0x00000090u, 64u, 1u, 1u};
    dcb.HleSetEsShader(es_regs, 0u);
    dcb.HleSetLsShader(ls_regs, 0u);
    dcb.HleSetCsShader(cs_regs, 0u);

    const std::array<u32, 4> ps_usage = {0x00020100u, 0x00020101u, 0x00020102u, 0x00020103u};
    dcb.HleSetPsShaderUsage(ps_usage.data(), static_cast<u32>(ps_usage.size()));

    // V# / T# / S# / ConstantBuffer / Pointer / single UserData / UserDataRegion / CS UserData.
    const std::array<u32, 4> vs_vsharp = {0x80102000u, 0x00200009u, 0x00001000u, 0x008F07FACu};
    const std::array<u32, 8> ps_tsharp = {
        0x00901000u, 0x00380009u, 0x0437077Fu, 0x90253000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    };
    const std::array<u32, 4> ps_ssharp = {0x0002C200u, 0x00000C00u, 0x00000800u, 0x00000000u};
    const std::array<u32, 4> vs_cbuf = {0x80204000u, 0x00100009u, 0x00000040u, 0x00804FACu};
    const u32 single_ud = 0xCAFEBABEu;
    const std::array<u32, 3> region_ud = {0x11112222u, 0x33334444u, 0x55556666u};
    const std::array<u32, 4> cs_vsharp = {0x70001000u, 0x00100009u, 0x00000200u, 0x00804FACu};

    dcb.HleSetShaderUserData(2u /*VS*/, 0u, vs_vsharp.data(), 4u);
    dcb.HleSetShaderUserData(2u /*VS*/, 4u, vs_cbuf.data(), 4u);
    dcb.HleSetPointerInUserData(2u /*VS*/, 8u, 0x00000009ABCD1230ull);
    dcb.HleSetShaderUserData(2u /*VS*/, 10u, &single_ud, 1u, false);
    dcb.HleSetShaderUserData(2u /*VS*/, 11u, region_ud.data(), 3u, true);
    dcb.HleSetShaderUserData(1u /*PS*/, 0u, ps_tsharp.data(), 8u);
    dcb.HleSetShaderUserData(1u /*PS*/, 8u, ps_ssharp.data(), 4u);
    dcb.HleSetShaderUserData(0u /*CS*/, 0u, cs_vsharp.data(), 4u);

    // Pre-seed upper 24 bits of VGT_DMA_BASE_HI (0xA1F9) and verify Op::IndexBase preserves them.
    dcb.HleSetContextReg(0xA1F9u, 0x5A770099u);
    dcb.HleSetIndexBuffer(0x00000012ABCD8800ull);
    dcb.HleSetPrimitiveType(0x06u /*TriangleStrip*/);
    dcb.HleSetIndexSize(0x01u /*Index32*/);
    dcb.HleSetNumInstances(4u);

    // Depth, blend, stencil, clip, and non-register packets (CB alloc + streamout flush).
    dcb.HleSetContextReg(0xA200u, 0x00000707u); // DB_DEPTH_CONTROL
    dcb.HleSetContextReg(0xA1E0u, 0x60011901u); // CB_BLEND0_CONTROL
    dcb.HleSetContextReg(0xA08Eu, 0x0000000Fu); // CB_TARGET_MASK
    dcb.HleSetContextReg(0xA204u, 0x00080000u); // PA_CL_CLIP_CNTL
    dcb.HleSetContextRegPair(0xA10Cu, 0x11223344u, 0x55667788u);
    const std::array<u32, 4> blend_rgba = {0x3F800000u, 0x3F000000u, 0x3E800000u, 0x3F800000u};
    dcb.HleSetContextRegRange(0xA105u, blend_rgba.data(), 4u);
    dcb.HleAdvanceNoReg(8u, false); // inline CB allocation NOP slice
    dcb.HleAdvanceNoReg(2u, true);  // SoVgtStreamoutFlush

    const u64 cmdptr_before_draw = dcb.CmdPtr();
    const u32 total_dwords = static_cast<u32>((cmdptr_before_draw - dcb.Begin()) / 4u);
    Check(total_dwords > 200u, "emitted realistic 200+ dword pre-draw packet stream");

    CompactRegs regs_hle{};
    regs_hle.SetDefaults();
    u64 fb_begin = 1u, fb_end = 2u;
    const bool zero_pm4 =
        BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), cmdptr_before_draw, regs_hle, fb_begin, fb_end);
    Check(zero_pm4, "ConsumeDirectDelta covers 100% of HLE sequence with zero PM4 fallback");
    CheckEq(fb_begin, fb_end, "out_pm4_fallback_begin == out_pm4_fallback_end");
    CheckEq(fb_begin, cmdptr_before_draw, "fallback range anchored at cmdptr_before_draw");

    CompactRegs regs_pm4{};
    regs_pm4.SetDefaults();
    DecodeReferencePm4Range(regs_pm4, dcb.Begin(), cmdptr_before_draw);

    AssertCompactRegsBitIdentical(regs_hle, regs_pm4, "full HLE vs full PM4 CompactRegs");
    CheckEq(regs_hle.reg_array[0xA1F9u], 0x5A770012u,
            "VGT_DMA_BASE_HI upper 24 bits preserved across OnSetIndexBuffer");

    const GnmHleDirectStats stats = BbGnmHle::GetGnmHleDirectStats();
    CheckEq(stats.hle_draws_zero_pm4, 1u, "1 zero-PM4 draw counted");
    CheckEq(stats.hle_draws_partial_pm4, 0u, "0 partial-PM4 draws");
    CheckEq(stats.hle_draws_full_pm4, 0u, "0 full-PM4 draws");
    CheckEq(stats.hle_pm4_dwords_skipped, total_dwords, "exact skipped PM4 dwords counted");
}

// 3. Mixed scenario: HLE calls -> direct guest raw SET_SH_REG & SET_CONTEXT_REG -> HLE draw.
void TestMixedHleAndDirectGuestRawPm4() {
    BbGnmHle::SetGnmHleDirectRegsForTest(1);
    GnmHleDirectState::ResetAllForTest();

    SimulatedGuestDcb dcb;

    const std::array<u32, 7> vs_regs = {0x01110000u, 0u, 0x002C0085u, 0x0000001Cu, 6u, 4u, 0u};
    const std::array<u32, 12> ps_regs = {
        0x02220000u, 0u, 0x002C00C9u, 0x00000018u, 0u, 4u, 2u, 2u, 3u, 0x10u, 0x10u, 0xFu,
    };
    const std::array<u32, 4> hle_vs_ud = {0xAAAAAAAAu, 0xBBBBBBBBu, 0xCCCCCCCCu, 0xDDDDDDDDu};
    const std::array<u32, 4> hle_ps_ud = {0x10000001u, 0x10000002u, 0x10000003u, 0x10000004u};

    dcb.HleSetVsShader(vs_regs, 0u, false);
    dcb.HleSetPsShader(&ps_regs, false, true);
    dcb.HleSetShaderUserData(2u /*VS*/, 0u, hle_vs_ud.data(), 4u);
    dcb.HleSetShaderUserData(1u /*PS*/, 0u, hle_ps_ud.data(), 4u);
    dcb.HleSetPrimitiveType(0x04u /*TriangleList*/);
    dcb.HleSetIndexSize(0x00u /*Index16*/);
    dcb.HleSetViewport(0u, 0.0f, 1.0f, {640.0f, -360.0f, 1.0f}, {640.0f, 360.0f, 0.0f});
    dcb.HleSetScreenScissor(16, 32, 1280, 720);

    const u64 raw_pm4_begin = dcb.CmdPtr();
    const u32 expected_skipped_dwords = static_cast<u32>((raw_pm4_begin - dcb.Begin()) / 4u);

    // Game directly appends raw PM4 packets into the DCB without going through libGnm:
    // overwrites PS user-data slots 2..5 (partially overlapping HLE slots 0..3!) and Context 0xA08E.
    const std::array<u32, 4> raw_ps_override = {0xDEAD0002u, 0xDEAD0003u, 0xBEEF0004u, 0xBEEF0005u};
    dcb.WriteRawSetShReg(0x2C0Cu + 2u, raw_ps_override.data(), 4u);
    const u32 raw_tmask = 0x000000FFu;
    dcb.WriteRawSetContextReg(0xA08Eu, &raw_tmask, 1u);

    const u64 cmdptr_before_draw = dcb.CmdPtr();
    Check(cmdptr_before_draw > raw_pm4_begin, "raw PM4 words appended");

    CompactRegs regs_mixed{};
    regs_mixed.SetDefaults();
    u64 fb_begin = 0u, fb_end = 0u;
    const bool all_hle =
        BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), cmdptr_before_draw, regs_mixed, fb_begin, fb_end);
    Check(!all_hle, "ConsumeDirectDelta reports remaining raw PM4 tail");
    CheckEq(fb_begin, raw_pm4_begin, "fallback begin equals exact start of raw PM4 tail");
    CheckEq(fb_end, cmdptr_before_draw, "fallback end equals cmdptr_before_draw");

    // Decode ONLY the narrow [fb_begin, fb_end) fallback tail on top of HLE state.
    DecodeReferencePm4Range(regs_mixed, fb_begin, fb_end);

    // Reference: decode the entire DCB [Begin(), cmdptr_before_draw) through PM4.
    CompactRegs regs_ref{};
    regs_ref.SetDefaults();
    DecodeReferencePm4Range(regs_ref, dcb.Begin(), cmdptr_before_draw);

    AssertCompactRegsBitIdentical(regs_mixed, regs_ref, "mixed HLE + raw PM4 tail vs full PM4");
    CheckEq(regs_mixed.ps_program.user_data[0], 0x10000001u, "HLE slot 0 preserved");
    CheckEq(regs_mixed.ps_program.user_data[1], 0x10000002u, "HLE slot 1 preserved");
    CheckEq(regs_mixed.ps_program.user_data[2], 0xDEAD0002u, "raw PM4 overwrote slot 2");
    CheckEq(regs_mixed.ps_program.user_data[5], 0xBEEF0005u, "raw PM4 wrote slot 5");

    const GnmHleDirectStats stats = BbGnmHle::GetGnmHleDirectStats();
    CheckEq(stats.hle_draws_zero_pm4, 0u, "0 zero-PM4 draws in mixed test");
    CheckEq(stats.hle_draws_partial_pm4, 1u, "1 partial-PM4 draw in mixed test");
    CheckEq(stats.hle_draws_full_pm4, 0u, "0 full-PM4 draws in mixed test");
    CheckEq(stats.hle_pm4_dwords_skipped, expected_skipped_dwords,
            "HLE prefix dwords counted as skipped");
}

// 4. Raw PM4 prefix + HLE + Raw PM4 tail AND interleaved HLE_1 -> Raw PM4 -> HLE_2 ordering.
void TestStreamSlicePrefixAndInterleavedFallback() {
    BbGnmHle::SetGnmHleDirectRegsForTest(1);
    GnmHleDirectState::ResetAllForTest();

    // Subcase A: Raw PM4 prefix -> HLE burst -> Raw PM4 tail via ConsumeDirectDeltaForStream.
    {
        SimulatedGuestDcb dcb;
        const u32 raw_prefix_depth = 0x00000703u;
        dcb.WriteRawSetContextReg(0xA200u, &raw_prefix_depth, 1u);
        const u64 hle_start = dcb.CmdPtr();

        const std::array<u32, 4> vs_ud = {0x01u, 0x02u, 0x03u, 0x04u};
        dcb.HleSetShaderUserData(2u, 0u, vs_ud.data(), 4u);
        dcb.HleSetPrimitiveType(0x04u);
        const u64 hle_end = dcb.CmdPtr();

        const u32 raw_tail_vs0 = 0x99887766u;
        dcb.WriteRawSetShReg(0x2C4Cu, &raw_tail_vs0, 1u);
        const u64 draw_cmdptr = dcb.CmdPtr();

        std::array<RegWrite, GnmHleDirectState::kInlineWrites> inline_out{};
        u32 inline_count = 0u;
        std::vector<RegWrite> overflow_out{};
        ConsumedDirectSlice slice{};
        const bool zero_pm4 = GnmHleDirectState::ConsumeDirectDeltaForStream(
            dcb.Ptr(), dcb.Begin(), dcb.Begin(), draw_cmdptr, true, inline_out.data(),
            static_cast<u32>(inline_out.size()), inline_count, overflow_out, slice);
        Check(!zero_pm4, "prefix+tail reports non-zero PM4 gap");
        Check(slice.hle_applied, "middle HLE slice was captured");
        CheckEq(slice.pm4_prefix_begin, dcb.Begin(), "exact raw prefix begin");
        CheckEq(slice.pm4_prefix_end, hle_start, "exact raw prefix end");
        CheckEq(slice.hle_begin, hle_start, "exact HLE begin");
        CheckEq(slice.hle_end, hle_end, "exact HLE end");
        CheckEq(slice.pm4_fallback_begin, hle_end, "exact raw tail begin");
        CheckEq(slice.pm4_fallback_end, draw_cmdptr, "exact raw tail end");

        CompactRegs stream_regs{};
        stream_regs.SetDefaults();
        DecodeReferencePm4Range(stream_regs, slice.pm4_prefix_begin, slice.pm4_prefix_end);
        for (u32 i = 0; i < inline_count; ++i) {
            GnmHleDirectState::ApplyRegWriteToCompactRegs(stream_regs, inline_out[i]);
        }
        DecodeReferencePm4Range(stream_regs, slice.pm4_fallback_begin, slice.pm4_fallback_end);

        CompactRegs ref_regs{};
        ref_regs.SetDefaults();
        DecodeReferencePm4Range(ref_regs, dcb.Begin(), draw_cmdptr);
        AssertCompactRegsBitIdentical(stream_regs, ref_regs, "raw prefix + HLE + raw tail order");
    }

    // Subcase B: Interleaved HLE_1 -> Raw PM4 (overwriting reg X) -> HLE_2 -> Draw.
    // Must invalidate HLE for this draw and fall back to full PM4 so Raw PM4 is never reordered!
    {
        GnmHleDirectState::ResetAllForTest();
        SimulatedGuestDcb dcb;

        // HLE_1 sets 0xA200 = 0x111 and 0xA1E0 = 0x222.
        dcb.HleSetContextReg(0xA200u, 0x00000111u);
        dcb.HleSetContextReg(0xA1E0u, 0x00000222u);

        // Guest raw PM4 overwrites 0xA200 = 0x999!
        const u32 raw_depth = 0x00000999u;
        dcb.WriteRawSetContextReg(0xA200u, &raw_depth, 1u);

        // HLE_2 sets 0xA08E = 0xF (does NOT touch 0xA200).
        dcb.HleSetContextReg(0xA08Eu, 0x0000000Fu);
        const u64 draw_cmdptr = dcb.CmdPtr();

        CompactRegs regs_hle{};
        regs_hle.SetDefaults();
        u64 fb_begin = 0u, fb_end = 0u;
        const bool all_hle =
            BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), draw_cmdptr, regs_hle, fb_begin, fb_end);
        Check(!all_hle, "interleaved HLE_1 -> raw -> HLE_2 triggers safe full-segment fallback");
        CheckEq(fb_begin, dcb.Begin(), "interleaved fallback starts at segment begin");
        CheckEq(fb_end, draw_cmdptr, "interleaved fallback ends at draw");
        DecodeReferencePm4Range(regs_hle, fb_begin, fb_end);

        CompactRegs regs_ref{};
        regs_ref.SetDefaults();
        DecodeReferencePm4Range(regs_ref, dcb.Begin(), draw_cmdptr);
        AssertCompactRegsBitIdentical(regs_hle, regs_ref, "interleaved causal order preserved");
        CheckEq(regs_hle.reg_array[0xA200u], 0x00000999u, "raw PM4 write between HLE calls intact");

        const GnmHleDirectStats stats = BbGnmHle::GetGnmHleDirectStats();
        CheckEq(stats.hle_draws_full_pm4, 1u, "interleaved step counted as full-PM4 fallback");
    }
}

// 5. Multi-draw continuity, inline-overflow (>192 writes), chunk rollover, and thread safety.
void TestMultiDrawOverflowRolloverAndConcurrency() {
    BbGnmHle::SetGnmHleDirectRegsForTest(1);
    GnmHleDirectState::ResetAllForTest();

    SimulatedGuestDcb dcb(4096u);
    CompactRegs regs_hle{};
    CompactRegs regs_ref{};
    regs_hle.SetDefaults();
    regs_ref.SetDefaults();

    // Draw 1: > 220 writes to exercise overflow_writes beyond kInlineWrites (192).
    for (u32 i = 0; i < 220u; ++i) {
        const u32 reg = 0xA105u + (i % 4u);
        dcb.HleSetContextReg(reg, 0x3F000000u + i);
    }
    dcb.HleSetPrimitiveType(0x04u);
    const u64 draw1_cmdptr = dcb.CmdPtr();
    u64 fb_b = 0, fb_e = 0;
    Check(BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), draw1_cmdptr, regs_hle, fb_b, fb_e),
          "Draw 1 with >192 overflow writes satisfied via zero-PM4");
    DecodeReferencePm4Range(regs_ref, dcb.Begin(), draw1_cmdptr);
    AssertCompactRegsBitIdentical(regs_hle, regs_ref, "Draw 1 overflow writes match PM4");

    // Emit DRAW_INDEX_2 (6 dwords = 24B) and advance watermark via NoteRangeConsumed.
    dcb.EmitDrawIndex2(36u, 0x0000000812340000ull);
    DecodeReferencePm4Range(regs_hle, draw1_cmdptr, dcb.CmdPtr());
    DecodeReferencePm4Range(regs_ref, draw1_cmdptr, dcb.CmdPtr());
    GnmHleDirectState::NoteRangeConsumed(dcb.Ptr(), dcb.Begin(), dcb.CmdPtr());

    // Draw 2 on the same DCB: incremental HLE state update.
    const std::array<u32, 4> ud2 = {0x42u, 0x43u, 0x44u, 0x45u};
    dcb.HleSetShaderUserData(1u /*PS*/, 4u, ud2.data(), 4u);
    dcb.HleSetNumInstances(7u);
    const u64 draw2_cmdptr = dcb.CmdPtr();
    Check(BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), draw2_cmdptr, regs_hle, fb_b, fb_e),
          "Draw 2 incremental HLE delta satisfied via zero-PM4");
    DecodeReferencePm4Range(regs_ref, dcb.CmdPtr() - (8u + 2u) * 4u, draw2_cmdptr);
    AssertCompactRegsBitIdentical(regs_hle, regs_ref, "Draw 2 incremental state matches PM4");

    // Chunk rollover to a new backing buffer on the same DCB struct.
    std::vector<u32> chunk2(1024u, 0u);
    dcb.ResetToBuffer(chunk2);
    dcb.HleSetScreenScissor(8, 8, 640, 480);
    const u64 draw3_cmdptr = dcb.CmdPtr();
    Check(BbGnmHle::ConsumeDirectDelta(dcb.Ptr(), draw3_cmdptr, regs_hle, fb_b, fb_e),
          "Chunk rollover self-resets watermark and hits zero-PM4");
    DecodeReferencePm4Range(regs_ref, dcb.Begin(), draw3_cmdptr);
    AssertCompactRegsBitIdentical(regs_hle, regs_ref, "Post-rollover state matches PM4");

    // Multi-threaded isolation across 4 worker threads x 8 DCBs each.
    std::array<std::thread, 4> workers;
    for (u32 t = 0; t < workers.size(); ++t) {
        workers[t] = std::thread([t]() {
            std::vector<SimulatedGuestDcb> local_dcbs(8);
            for (u32 round = 0; round < 16u; ++round) {
                for (u32 d = 0; d < local_dcbs.size(); ++d) {
                    SimulatedGuestDcb& cb = local_dcbs[d];
                    cb.ResetToBuffer(cb.words);
                    GnmHleDirectState::ResetDcb(cb.Ptr());

                    const u32 tag = (t << 24) | (round << 8) | d;
                    const std::array<u32, 4> ud = {tag, tag ^ 0x55AA55AAu, tag + 1u, tag + 2u};
                    cb.HleSetShaderUserData(2u, (d * 2u) % 12u, ud.data(), 4u);
                    cb.HleSetPrimitiveType((d + round) & 0x1Fu);
                    cb.HleSetContextReg(0xA08Eu, 0xFu << (d & 3u));

                    CompactRegs got{}, want{};
                    got.SetDefaults();
                    want.SetDefaults();
                    u64 b = 0, e = 0;
                    const bool ok =
                        BbGnmHle::ConsumeDirectDelta(cb.Ptr(), cb.CmdPtr(), got, b, e);
                    if (!ok) {
                        DecodeReferencePm4Range(got, b, e);
                    }
                    DecodeReferencePm4Range(want, cb.Begin(), cb.CmdPtr());
                    if (std::memcmp(&got, &want, sizeof(CompactRegs)) != 0) {
                        std::abort();
                    }
                }
            }
        });
    }
    for (std::thread& th : workers) {
        th.join();
    }
    ++g_checks;

    BbGnmHle::SetGnmHleDirectRegsForTest(-1);
    GnmHleDirectState::ResetAllForTest();
}

void TestGbufferMrtAndDepthMetaDelta() {
    GnmHleDirectState::ResetAllForTest();
    GnmHleDirectState::ResetStatsForTest();
    BbGnmHle::SetGnmHleDirectRegsForTest(1);

    SimulatedGuestDcb dcb(2048);
    CompactRegs regs_hle{}, regs_ref{};
    regs_hle.SetDefaults();
    regs_ref.SetDefaults();

    // 5-MRT G-buffer + Depth Target + PS/VS + Blend + DepthStencil + Viewport + Scissor.
    for (u32 slot = 0; slot < 5u; ++slot) {
        const std::array<u32, 16> rt = {
            0x00400000u + slot * 0x10000u,
            0x000000EFu,
            0x00011FFFu,
            0x00000000u,
            0x00000028u,
            0x00000001u,
            (1080u << 16) | 1920u,
            0x00000000u,
            0x00000000u,
            0x00000000u,
            0x00000000u,
        };
        dcb.HleSetRenderTarget(slot, &rt);
    }
    const std::array<u32, 14> db = {
        0x00000027u, 0x00000001u, 0x00520000u, 0x00530000u,
        0x000000EFu, 0x00011FFFu, ((135u << 11) | 239u), 0x00000000u,
        0x00000000u, 0x00540000u, 0x00000020u, 0x00000100u,
        (1080u << 16) | 1920u, 0u,
    };
    dcb.HleSetDepthRenderTarget(&db);
    dcb.HleSetContextReg(0xA08Eu, 0xFFFFFu);
    dcb.HleSetContextReg(0xA200u, 0x7u);
    dcb.HleSetViewport(0u, 0.0f, 1.0f, {960.0f, -540.0f, 1.0f}, {960.0f, 540.0f, 0.0f});
    dcb.HleSetScreenScissor(0, 0, 1920, 1080);

    std::array<RegWrite, GnmHleDirectState::kInlineWrites> inline_buf{};
    u32 inline_count = 0u;
    std::vector<RegWrite> overflow_buf{};
    ConsumedDirectSlice slice{};
    const bool zero_pm4 = GnmHleDirectState::ConsumeDirectDeltaForStream(
        dcb.Ptr(), dcb.Begin(), dcb.Begin(), dcb.CmdPtr(), true, inline_buf.data(),
        static_cast<u32>(inline_buf.size()), inline_count, overflow_buf, slice);
    Check(zero_pm4 && slice.hle_applied, "5-MRT G-buffer + DB slice hits zero-PM4 HLE path");
    Check(slice.delta_meta.db_dirty, "db_dirty recorded on 5-MRT G-buffer + DB");
    Check(slice.delta_meta.has_target_hint_reg, "has_target_hint_reg recorded");
    CheckEq(slice.delta_meta.cb_dirty_mask, 0x1Fu, "cb_dirty_mask has all 5 MRTs (0..4)");
    CheckEq(slice.delta_meta.extent_count, 6u, "extent_count has 5 CB + 1 DB hints");

    const RegWrite* wptr = overflow_buf.empty() ? inline_buf.data() : overflow_buf.data();
    const std::size_t wcnt =
        overflow_buf.empty() ? static_cast<std::size_t>(inline_count) : overflow_buf.size();
    for (std::size_t i = 0; i < wcnt; ++i) {
        GnmHleDirectState::ApplyRegWriteToCompactRegs(regs_hle, wptr[i]);
    }
    DecodeReferencePm4Range(regs_ref, dcb.Begin(), dcb.CmdPtr());
    AssertCompactRegsBitIdentical(regs_hle, regs_ref, "5-MRT G-buffer + DB matches PM4");

    BbGnmHle::SetGnmHleDirectRegsForTest(-1);
    GnmHleDirectState::ResetAllForTest();
}

} // namespace

// 7. Wave 7A regression: macro-tile padded DepthRenderTarget (136*8=1088 vs m_size=1920x1080),
//    waitForGraphicsWrites continuity, and transition to half-res 960x540 fog pass.
void TestWave7DepthUnpaddedExtentAndFogPassSequence() {
    GnmHleDirectState::ResetAllForTest();
    GnmHleDirectState::ResetStatsForTest();
    BbGnmHle::SetGnmHleDirectRegsForTest(1);

    // 1920x1080 depth buffer uses 240x136 8x8 macro-tiles -> tile-padded height is 1088, while
    // target[12] (m_size at +0x30) stores the true unpadded 1920x1080 extent.
    std::array<u32, 14> db_1080 = {
        0x00000027u, 0x00000001u, 0x00520000u, 0x00530000u,
        0x000000EFu, 0x00011FFFu, ((135u << 11) | 239u), 0x00000000u,
        0x00000000u, 0x00540000u, 0x00000020u, 0x00000100u,
        (1080u << 16) | 1920u, 0u,
    };
    CheckEq(BbGnmHle::ExtractDepthRenderTargetExtent(db_1080.data()),
            (1080u << 16) | 1920u,
            "ExtractDepthRenderTargetExtent uses unpadded target[12] (1920x1080, not 1088)");

    std::array<u32, 14> db_zero_msize = db_1080;
    db_zero_msize[12] = 0u;
    CheckEq(BbGnmHle::ExtractDepthRenderTargetExtent(db_zero_msize.data()),
            (1088u << 16) | 1920u,
            "ExtractDepthRenderTargetExtent falls back to macro-tile size when target[12] == 0");

    SimulatedGuestDcb dcb(4096u);
    CompactRegs regs_hle{}, regs_ref{};
    regs_hle.SetDefaults();
    regs_ref.SetDefaults();

    // Pass 1: 5-MRT 1920x1080 G-buffer + 1920x1080 DB (macro-tile 1088).
    for (u32 slot = 0; slot < 5u; ++slot) {
        const std::array<u32, 16> rt = {
            0x00400000u + slot * 0x10000u, 0x000000EFu, 0x00011FFFu, 0u,
            0x00000028u, 0x00000001u, (1080u << 16) | 1920u, 0u,
        };
        dcb.HleSetRenderTarget(slot, &rt);
    }
    dcb.HleSetDepthRenderTarget(&db_1080);
    dcb.HleSetContextReg(0xA08Eu, 0xFFFFFu);
    dcb.HleSetViewport(0u, 0.0f, 1.0f, {960.0f, -540.0f, 1.0f}, {960.0f, 540.0f, 0.0f});
    dcb.HleSetScreenScissor(0, 0, 1920, 1080);

    std::array<RegWrite, GnmHleDirectState::kInlineWrites> inline_buf{};
    u32 inline_count = 0u;
    std::vector<RegWrite> overflow_buf{};
    ConsumedDirectSlice slice1{};
    Check(GnmHleDirectState::ConsumeDirectDeltaForStream(
              dcb.Ptr(), dcb.Begin(), dcb.Begin(), dcb.CmdPtr(), true, inline_buf.data(),
              static_cast<u32>(inline_buf.size()), inline_count, overflow_buf, slice1),
          "Pass 1 G-buffer + DB slice zero-PM4");
    bool saw_db_1080 = false;
    for (u32 e = 0; e < slice1.delta_meta.extent_count; ++e) {
        if (slice1.delta_meta.extents[e].is_db != 0u) {
            CheckEq(slice1.delta_meta.extents[e].raw_extent, (1080u << 16) | 1920u,
                    "DB extent hint carries unpadded 1920x1080 for SceneTargets::EligibleScene");
            saw_db_1080 = true;
        }
    }
    Check(saw_db_1080, "DB extent hint present in slice1");
    for (u32 i = 0; i < inline_count; ++i) {
        GnmHleDirectState::ApplyRegWriteToCompactRegs(regs_hle, inline_buf[i]);
    }
    DecodeReferencePm4Range(regs_ref, dcb.Begin(), dcb.CmdPtr());
    AssertCompactRegsBitIdentical(regs_hle, regs_ref, "Pass 1 G-buffer regs match PM4");

    const u64 draw1_before = dcb.CmdPtr();
    dcb.EmitDrawIndex2(36u, 0x0000000810000000ull);
    DecodeReferencePm4Range(regs_hle, draw1_before, dcb.CmdPtr());
    DecodeReferencePm4Range(regs_ref, draw1_before, dcb.CmdPtr());
    GnmHleDirectState::NoteRangeConsumed(dcb.Ptr(), dcb.Begin(), dcb.CmdPtr());

    // Barrier + transition to Pass 2: half-res 960x540 fog pass (slot 0 = 960x540, slots 1..4 = null, DB = null).
    const u64 pass2_walk_cursor = dcb.CmdPtr();
    GnmHleDirectState::OnAdvanceNoReg(dcb.Ptr(), 28u); // waitForGraphicsWrites (IT_ACQUIRE_MEM, 7 dw)
    {
        u32* acq = dcb.AllocDwords(7u);
        acq[0] = MakeType3(Pm4Op::kAcquireMem, 6u);
        for (u32 k = 1u; k < 7u; ++k) acq[k] = 0u;
    }
    const std::array<u32, 16> fog_rt0 = {
        0x00600000u, 0x00000077u, 0x00004FFFu, 0u,
        0x00000028u, 0x00000001u, (540u << 16) | 960u, 0u,
    };
    dcb.HleSetRenderTarget(0u, &fog_rt0);
    for (u32 slot = 1u; slot < 5u; ++slot) {
        dcb.HleSetRenderTarget(slot, nullptr);
    }
    dcb.HleSetDepthRenderTarget(nullptr);
    dcb.HleSetContextReg(0xA08Eu, 0xFu);
    dcb.HleSetContextReg(0xA200u, 0u);
    dcb.HleSetViewport(0u, 0.0f, 1.0f, {480.0f, -270.0f, 1.0f}, {480.0f, 270.0f, 0.0f});
    dcb.HleSetScreenScissor(0, 0, 960, 540);

    ConsumedDirectSlice slice2{};
    inline_count = 0u;
    overflow_buf.clear();
    Check(GnmHleDirectState::ConsumeDirectDeltaForStream(
              dcb.Ptr(), dcb.Begin(), pass2_walk_cursor, dcb.CmdPtr(), true, inline_buf.data(),
              static_cast<u32>(inline_buf.size()), inline_count, overflow_buf, slice2),
          "Pass 2 half-res fog transition with waitForGraphicsWrites hits zero-PM4 HLE path");
    CheckEq(slice2.delta_meta.extent_count, 6u, "Pass 2 records 5 CB + 1 null DB extent hints");
    for (u32 e = 0; e < slice2.delta_meta.extent_count; ++e) {
        const auto& ext = slice2.delta_meta.extents[e];
        if (ext.is_db != 0u) {
            CheckEq(ext.raw_extent, 0u, "unbound DB resets extent hint to 0");
        } else if (ext.slot == 0u) {
            CheckEq(ext.raw_extent, (540u << 16) | 960u, "fog RT0 extent is 960x540");
        } else {
            CheckEq(ext.raw_extent, 0u, "unbound MRT slot resets extent hint to 0");
        }
    }
    for (u32 i = 0; i < inline_count; ++i) {
        GnmHleDirectState::ApplyRegWriteToCompactRegs(regs_hle, inline_buf[i]);
    }
    DecodeReferencePm4Range(regs_ref, pass2_walk_cursor, dcb.CmdPtr());
    AssertCompactRegsBitIdentical(regs_hle, regs_ref, "Pass 2 half-res fog CompactRegs match PM4");

    BbGnmHle::SetGnmHleDirectRegsForTest(-1);
    GnmHleDirectState::ResetAllForTest();
}

int main() {
    TestRollbackAndDefaultDisabled();
    TestFullHleBitExactEquivalence();
    TestMixedHleAndDirectGuestRawPm4();
    TestStreamSlicePrefixAndInterleavedFallback();
    TestMultiDrawOverflowRolloverAndConcurrency();
    TestGbufferMrtAndDepthMetaDelta();
    TestWave7DepthUnpaddedExtentAndFogPassSequence();
    std::printf("wave6-direct-hle-no-pm4-test: ALL %d checks PASSED\n", g_checks);
    return 0;
}

// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Differential test of the v2 table decoder against the old gcn/decoder.cpp on synthetic
// instructions of every encoding and opcode in the generated table, plus literals, SDWA and
// DPP. The full-game corpus is checked by bb-probe --decode-check.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

#include "gcn/decoder.h"
#include "gcn/isa.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/decode/encoding.h"
#include "shader/v2/decode/table.h"

namespace {

using GcnV2::Encoding;

void Put32(u8* p, u32 value) {
    p[0] = u8(value);
    p[1] = u8(value >> 8);
    p[2] = u8(value >> 16);
    p[3] = u8(value >> 24);
}

void Put64(u8* p, u64 value) {
    Put32(p, u32(value));
    Put32(p + 4, u32(value >> 32));
}

/// One 32-bit instruction with operands valid in every encoding.
u32 MakeWord(Encoding encoding, u32 op, u32 variant) {
    const u32 src0 = 0x100u + variant;
    const u32 src1 = 0x110u + variant;
    const u32 dst = 0x130u + variant;
    switch (encoding) {
    case Encoding::SOP2:
        return (0x2u << 30) | (op << 23) | (0x40 + (variant & 7)) | ((0x48 + (variant & 7)) << 8) |
               ((0x50 + (variant & 7)) << 16);
    case Encoding::SOPK:
        return (0xBu << 28) | (op << 23) | ((0x58 + (variant & 7)) << 16) | 0x1234;
    case Encoding::SOP1:
        return (0x17Du << 23) | (op << 8) | (0x60 + (variant & 7)) |
               ((0x68 + (variant & 7)) << 16);
    case Encoding::SOPC:
        return (0x17Eu << 23) | (op << 16) | (0x70 + (variant & 7)) |
               ((0x78 + (variant & 7)) << 8);
    case Encoding::SOPP:
        return (0x17Fu << 23) | (op << 16) | 0x1234;
    case Encoding::SMRD:
        return (0x18u << 27) | (op << 22) | ((0x20 + (variant & 7)) << 9) |
               ((0x28 + (variant & 7)) << 15) | 4;
    case Encoding::VOP1:
        return (0x3Fu << 25) | (op << 9) | src0 | (dst << 17);
    case Encoding::VOP2:
        return (op << 25) | src0 | (((src1 - 0x100) & 0xFF) << 9) |
               (((dst - 0x100) & 0xFF) << 17);
    case Encoding::VOPC:
        return (0x3Eu << 25) | (op << 17) | src0 | (((src1 - 0x100) & 0xFF) << 9);
    case Encoding::VINTRP:
        return (0x32u << 26) | (op << 16) | (variant & 0xFF) | (((variant + 1) & 0xFF) << 18);
    case Encoding::DS:
        return (0x36u << 26) | (op << 18);
    case Encoding::MUBUF:
        return (0x38u << 26) | (op << 18);
    case Encoding::MTBUF:
        return (0x3Au << 26) | (op << 16);
    case Encoding::MIMG:
        return (0x3Cu << 26) | (op << 18);
    case Encoding::EXP:
        return 0x3Eu << 26;
    default:
        return 0;
    }
}

/// One 64-bit instruction (VOP3, VOP3P, MUBUF, MTBUF, MIMG, DS, EXP).
u64 MakeWord64(Encoding encoding, u32 op, u32 variant) {
    const u32 src0 = 0x100u + variant;
    const u32 src1 = 0x110u + variant;
    const u32 src2 = 0x120u + variant;
    const u32 dst = 0x130u + variant;
    switch (encoding) {
    case Encoding::VOP3:
        return u64((0x34u << 26) | ((op & 0x1FF) << 17) | (((op >> 9) & 1) << 16)) |
               (dst & 0xFF) | (u64(src0) << 32) | (u64(src1) << 41) | (u64(src2) << 50);
    case Encoding::VOP3P:
        return u64((0x33u << 26) | (op << 16)) | (dst & 0xFF) | (u64(src0) << 32) |
               (u64(src1) << 41) | (u64(src2) << 50);
    case Encoding::MUBUF:
    case Encoding::MTBUF:
        return u64(MakeWord(encoding, op, variant)) | (u64(src0) << 32) | (u64(src1) << 40) |
               (u64(src2) << 48) | (u64(dst & 0xFF) << 56);
    case Encoding::MIMG:
        return u64(MakeWord(encoding, op, variant)) | (u64(src0) << 32) | (u64(dst & 0xFF) << 40) |
               (u64(src2) << 48) | (u64(src1) << 53);
    case Encoding::DS:
        return u64(MakeWord(encoding, op, variant)) | (u64(src0) << 32) | (u64(src1) << 40) |
               (u64(src2) << 48) | (u64(dst & 0xFF) << 56);
    case Encoding::EXP:
        return u64(MakeWord(encoding, op, variant)) | (u64(src0) << 32) | (u64(src1) << 40) |
               (u64(src2) << 48) | (u64(dst & 0xFF) << 56);
    default:
        return MakeWord(encoding, op, variant);
    }
}

bool SameOperand(const GcnIsa::InstOperand& old, const GcnV2::InstOperand& now) {
    return u32(old.field) == u32(now.field) && u32(old.type) == u32(now.type) &&
           old.code == now.code && old.input_modifier.neg == now.input_modifier.neg &&
           old.input_modifier.neg_hi == now.input_modifier.neg_hi &&
           old.input_modifier.abs == now.input_modifier.abs &&
           old.input_modifier.sext == now.input_modifier.sext &&
           old.output_modifier.clamp == now.output_modifier.clamp &&
           old.output_modifier.multiplier == now.output_modifier.multiplier &&
           old.op_sel.op_sel == now.op_sel.op_sel &&
           old.op_sel.op_sel_hi == now.op_sel.op_sel_hi &&
           u32(old.sdwa_sel) == u32(now.sdwa_sel) &&
           u32(old.sdwa_dst) == u32(now.sdwa_dst) &&
           old.dpp.has_value() == now.dpp.has_value() &&
           (!old.dpp.has_value() ||
            (u32(old.dpp->op) == u32(now.dpp->op) && old.dpp->value == now.dpp->value &&
             old.dpp->bc == now.dpp->bc && old.dpp->row_mask == now.dpp->row_mask &&
             old.dpp->bank_mask == now.dpp->bank_mask));
}

bool Same(const GcnIsa::GcnInst& old, const GcnV2::Inst& now) {
    if (u32(old.encoding) != u32(now.encoding) ||
        GcnIsa::NumberIn(old.encoding, old.opcode) != now.opcode ||
        GcnIsa::NameOf(old.opcode) != now.name ||
        u32(old.inst_class) != u32(now.format.inst_class) ||
        u32(old.category) != u32(now.format.inst_category) || old.length != now.length ||
        old.src_count != now.src_count || old.dst_count != now.dst_count) {
        return false;
    }
    if (std::memcmp(&old.control, &now.control, sizeof(GcnIsa::InstControl)) != 0) {
        return false;
    }
    for (u32 i = 0; i < GcnIsa::GcnMaxSrcCount; ++i) {
        if (!SameOperand(old.src[i], now.src[i])) {
            return false;
        }
    }
    for (u32 i = 0; i < GcnIsa::GcnMaxDstCount; ++i) {
        if (!SameOperand(old.dst[i], now.dst[i])) {
            return false;
        }
    }
    return true;
}

bool Check(Encoding encoding, u32 op, u32 variant) {
    alignas(8) std::array<u8, 64> bytes{};
    const u32 length = GcnV2::EncodingLength(encoding);
    if (length == 8) {
        Put64(bytes.data(), MakeWord64(encoding, op, variant));
    } else {
        Put32(bytes.data(), MakeWord(encoding, op, variant));
    }
    const u32* old_ptr = reinterpret_cast<const u32*>(bytes.data());
    const GcnIsa::GcnInst old = GcnIsa::Decode(old_ptr);
    std::vector<GcnV2::Inst> now;
    GcnV2::DecodeError error;
    if (!GcnV2::DecodeProgram(std::span<const u8>(bytes.data(), length), now, &error) ||
        now.size() != 1) {
        std::fprintf(stderr, "v2 decode failed: enc %u op %u: %s at %u\n", u32(encoding), op,
                     error.message.c_str(), error.offset);
        return false;
    }
    if (!Same(old, now[0])) {
        std::fprintf(stderr, "mismatch: enc %u op %u (old %s)\n", u32(encoding), op,
                     std::string(GcnIsa::NameOf(old.opcode)).c_str());
        return false;
    }
    return true;
}

u32 EncodingNumber(Encoding encoding) {
    switch (encoding) {
    case Encoding::SOP2: return 45;
    case Encoding::SOPK: return 22;
    case Encoding::SOP1: return 54;
    case Encoding::SOPC: return 17;
    case Encoding::SOPP: return 27;
    case Encoding::VOPC: return 248;
    case Encoding::VOP2: return 60;
    case Encoding::VOP1: return 86;
    case Encoding::VOP3: return 1024;
    case Encoding::VINTRP: return 3;
    case Encoding::SMRD: return 32;
    case Encoding::DS: return 256;
    case Encoding::MUBUF: return 114;
    case Encoding::MTBUF: return 8;
    case Encoding::MIMG: return 112;
    case Encoding::EXP: return 1;
    case Encoding::VOP3P: return 35;
    default: return 0;
    }
}

bool TableHasFormat(Encoding encoding, u32 op) {
    const auto& format = GcnV2::FormatOf(encoding, op);
    return format.src_type != GcnV2::ScalarType::Undefined &&
           format.dst_type != GcnV2::ScalarType::Undefined;
}

bool HasExtraLiteral(Encoding encoding, u32 op) {
    const std::string_view name = GcnV2::NameOf(encoding, op);
    return name == "S_SETREG_IMM32_B32" || name == "V_MADMK_F32" || name == "V_MADAK_F32";
}

bool TestAll() {
    bool ok = true;
    constexpr std::array encodings{
        Encoding::SOP2, Encoding::SOPK, Encoding::SOP1, Encoding::SOPC, Encoding::SOPP,
        Encoding::VOPC, Encoding::VOP2, Encoding::VOP1, Encoding::VINTRP, Encoding::SMRD,
        Encoding::DS, Encoding::MUBUF, Encoding::MTBUF, Encoding::MIMG, Encoding::EXP,
        Encoding::VOP3P};
    for (const Encoding encoding : encodings) {
        for (u32 op = 0; op < EncodingNumber(encoding); ++op) {
            if (!TableHasFormat(encoding, op) || HasExtraLiteral(encoding, op)) {
                continue;
            }
            ok &= Check(encoding, op, op & 7);
        }
    }
    // VOP3 covers both native VOP3 instructions and the VOPC/VOP2/VOP1 forms.
    for (u32 op = 0; op < EncodingNumber(Encoding::VOP3); ++op) {
        if (!TableHasFormat(Encoding::VOP3, op)) {
            continue;
        }
        ok &= Check(Encoding::VOP3, op, op & 7);
    }
    return ok;
}

bool CheckExtra(u32 word, u32 extra) {
    alignas(8) std::array<u8, 64> bytes{};
    Put32(bytes.data(), word);
    Put32(bytes.data() + 4, extra);
    const u32* old_ptr = reinterpret_cast<const u32*>(bytes.data());
    const GcnIsa::GcnInst old = GcnIsa::Decode(old_ptr);
    std::vector<GcnV2::Inst> now;
    GcnV2::DecodeError error;
    const bool decoded = GcnV2::DecodeProgram(std::span<const u8>(bytes.data(), 8), now, &error);
    if (!decoded || now.size() != 1) {
        std::fprintf(stderr, "v2 extra decode failed: ok=%d n=%zu err='%s' at %u\n", int(decoded),
                     now.size(), error.message.c_str(), error.offset);
        return false;
    }
    if (!Same(old, now[0])) {
        std::fprintf(stderr, "extra mismatch: %s\n", std::string(GcnIsa::NameOf(old.opcode)).c_str());
        return false;
    }
    return true;
}

bool TestExtras() {
    bool ok = true;
    // S_SETREG_IMM32_B32 (SOPK 21): an extra literal dword.
    ok &= CheckExtra((0xBu << 28) | (21u << 23) | (0x60u << 16), 0xDEADBEEFu);
    // V_MADMK_F32 (VOP2 32) and V_MADAK_F32 (33) add a literal source.
    ok &= CheckExtra((32u << 25) | 0x100u | (4u << 9) | (5u << 17), 0x3F800000u);
    ok &= CheckExtra((33u << 25) | 0x100u | (4u << 9) | (5u << 17), 0x3F800000u);
    // SMRD's offset register slot can be LiteralConst (0xff): the decoder consumes a literal.
    ok &= CheckExtra((0x18u << 27) | (3u << 22) | (1u << 15) | 0xFFu, 0x12345678u);
    // A literal source (VOP1 V_MOV_B32): source 0 is LiteralConst.
    ok &= CheckExtra((0x3Fu << 25) | (1u << 9) | 255u | (5u << 17), 0xDEADBEEFu);
    // SDWA on VOP1 (V_MOV_B32, op 1): source 0 is the SDWA dword.
    ok &= CheckExtra((0x3Fu << 25) | (1u << 9) | 249u | (5u << 17), 0x00000011u);
    // SDWA on VOP2 (V_ADD_F32, op 3) and VOPC (V_CMP_EQ_F32, op 2).
    ok &= CheckExtra((3u << 25) | (4u << 9) | (5u << 17) | 249u, 0x00000011u);
    ok &= CheckExtra((0x3Eu << 25) | (2u << 17) | (4u << 9) | 249u, 0x00000011u);
    // DPP on VOP1 (V_MOV_B32) and VOP2 (V_ADD_F32): source 0 is the DPP dword (quad perm).
    ok &= CheckExtra((0x3Fu << 25) | (1u << 9) | 250u | (5u << 17), 0x000001A5u);
    ok &= CheckExtra((3u << 25) | (4u << 9) | (5u << 17) | 250u, 0x000001A5u);
    return ok;
}

bool TestErrors() {
    bool ok = true;
    alignas(8) std::array<u8, 8> bytes{};
    // Invalid DPP control 0x100 (reserved): the old decoder stops; v2 must fail cleanly.
    Put32(bytes.data(), (0x3Fu << 25) | (1u << 9) | 250u | (5u << 17));
    Put32(bytes.data() + 4, 0x100u << 8);
    {
        std::vector<GcnV2::Inst> now;
        GcnV2::DecodeError error;
        ok &= !GcnV2::DecodeProgram(bytes, now, &error) && !error.message.empty();
    }
    // Truncated SMRD literal (offset 0xFF needs a following dword).
    bytes.fill(0);
    Put32(bytes.data(), (0x18u << 27) | (3u << 22) | (1u << 15) | 0xFFu);
    {
        std::vector<GcnV2::Inst> now;
        GcnV2::DecodeError error;
        ok &= !GcnV2::DecodeProgram(std::span<const u8>(bytes.data(), 4), now, &error);
    }
    // Illegal encoding.
    bytes.fill(0xFF);
    {
        std::vector<GcnV2::Inst> now;
        GcnV2::DecodeError error;
        ok &= !GcnV2::DecodeProgram(std::span<const u8>(bytes.data(), 4), now, &error);
    }
    return ok;
}

} // namespace

int main() {
    if (!TestAll() || !TestExtras() || !TestErrors()) {
        return 1;
    }
    std::printf("gcn-decode-test: PASS\n");
    return 0;
}

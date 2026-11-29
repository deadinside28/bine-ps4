// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bb-probe --decode-check replacement: scan a game's files and decode every program with both
// the old gcn/decoder.cpp and the v2 table decoder, comparing every instruction field.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gcn/decoder.h"
#include "gcn/isa.h"
#include "render/shader_scan.h"
#include "shader/v2/decode/decode.h"

extern bool g_bb_assert_throws;

namespace {

struct Stats {
    u64 programs = 0;
    u64 instructions = 0;
    u64 matched = 0;
    u64 mismatched = 0;
    u64 old_failed = 0;
    u64 new_failed = 0;
    u64 mismatch_programs = 0;
    u64 printed = 0;
};

Stats stats;
std::mutex visit_mutex;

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

bool OldDecode(std::span<const u8> code, std::vector<GcnIsa::GcnInst>& out) {
    out.clear();
    // The old decoder loads 32-bit words; a game's code offset is not 4-byte aligned in the
    // scanned buffer, so decode from a copied aligned buffer.
    const size_t word_count = code.size() / 4;
    std::vector<u32> words(word_count + 8, 0);
    std::memcpy(words.data(), code.data(), word_count * sizeof(u32));
    const u32* ptr = words.data();
    const u32* end = ptr + word_count;
    try {
        while (ptr < end) {
            GcnIsa::GcnInst inst = GcnIsa::Decode(ptr);
            out.push_back(inst);
            if (inst.encoding == GcnIsa::InstEncoding::ILLEGAL || inst.length == 0) {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return ptr == end;
}

void PrintMismatch(const BbShaderScan::Program& program, size_t index, u32 offset,
                   const GcnIsa::GcnInst* old, const GcnV2::Inst* now) {
    if (stats.printed >= 20) {
        return;
    }
    ++stats.printed;
    std::printf("  mismatch hash=0x%016llx stage=%s inst=%zu offset=%u",
                (unsigned long long)program.hash, BbShaderScan::StageName(program.type), index,
                offset);
    if (old != nullptr) {
        std::printf(" old=%s enc=%u len=%u", std::string(GcnIsa::NameOf(old->opcode)).c_str(),
                    u32(old->encoding), old->length);
    } else {
        std::printf(" old=<missing>");
    }
    if (now != nullptr) {
        std::printf(" new=%s enc=%u len=%u\n", now->name, u32(now->encoding), now->length);
    } else {
        std::printf(" new=<missing>\n");
    }
}

void Visit(void*, const BbShaderScan::Program& program, std::span<const u8> code) {
    // The scanner calls visitors from several workers; the old decoder's diagnostics and the
    // statistics are process-wide, so decode one program at a time.
    std::lock_guard lock{visit_mutex};
    ++stats.programs;
    std::vector<GcnIsa::GcnInst> old;
    std::vector<GcnV2::Inst> now;
    const bool old_ok = OldDecode(code, old);
    GcnV2::DecodeError error;
    const bool new_ok = GcnV2::DecodeProgram(code, now, &error);
    if (!old_ok) {
        ++stats.old_failed;
    }
    if (!new_ok) {
        ++stats.new_failed;
    }
    if (!old_ok || !new_ok) {
        ++stats.mismatch_programs;
        if (stats.printed < 20) {
            std::printf("  decode failure hash=0x%016llx stage=%s old=%s new=%s (%s at %u)\n",
                        (unsigned long long)program.hash, BbShaderScan::StageName(program.type),
                        old_ok ? "ok" : "failed", new_ok ? "ok" : "failed",
                        error.message.c_str(), error.offset);
            ++stats.printed;
        }
        stats.instructions += old_ok ? old.size() : now.size();
        return;
    }
    stats.instructions += old.size();
    const size_t common = std::min(old.size(), now.size());
    u32 offset = 0;
    bool program_ok = true;
    for (size_t i = 0; i < common; ++i) {
        if (!Same(old[i], now[i])) {
            program_ok = false;
            ++stats.mismatched;
            PrintMismatch(program, i, offset, &old[i], &now[i]);
        } else {
            ++stats.matched;
        }
        offset += old[i].length;
    }
    if (old.size() != now.size()) {
        program_ok = false;
        stats.mismatched += old.size() - common + now.size() - common;
        PrintMismatch(program, common, offset, common < old.size() ? &old[common] : nullptr,
                      common < now.size() ? &now[common] : nullptr);
    }
    if (!program_ok) {
        ++stats.mismatch_programs;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s GAME_DIR...\n", argv[0]);
        return 2;
    }
    g_bb_assert_throws = true;
    for (int i = 1; i < argc; ++i) {
        if (BbShaderScan::ScanGame(argv[i], nullptr, Visit, nullptr) != 0) {
            std::fprintf(stderr, "decode-check: scan of %s failed\n", argv[i]);
            return 1;
        }
    }
    std::printf("decode-check: programs %llu, instructions %llu, matched %llu, mismatched %llu, "
                "mismatch programs %llu, old failures %llu, new failures %llu\n",
                (unsigned long long)stats.programs, (unsigned long long)stats.instructions,
                (unsigned long long)stats.matched, (unsigned long long)stats.mismatched,
                (unsigned long long)stats.mismatch_programs, (unsigned long long)stats.old_failed,
                (unsigned long long)stats.new_failed);
    return stats.mismatched == 0 && stats.old_failed == 0 && stats.new_failed == 0 ? 0 : 1;
}

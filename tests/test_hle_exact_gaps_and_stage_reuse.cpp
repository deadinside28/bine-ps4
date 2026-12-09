// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <cstdio>
#include <memory>

#include "cp/cp_pm4.h"
#include "gnm_lib/gnm_hle_direct_state.h"
#include "render/game_vk_recorder.h"
#include "render/game_vk_stream.h"

namespace GVK = Vulkan::GameVkDirect;

namespace {
int g_failures = 0;

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

constexpr u32 MakeType3(BbCp::Op op, u32 body_words, bool predicated = false) noexcept {
    return (3u << 30) | (((body_words - 1u) & 0x3FFFu) << 16) | (static_cast<u32>(op) << 8) |
           (predicated ? 1u : 0u);
}

void TestExactGaps() {
    using BbGnmHle::GnmHleDirectState;
    struct FakeDcb {
        u64 beginptr = 0;
        u64 endptr = 0;
        u64 cmdptr = 0;
        std::array<u32, 4096> buf{};
    };

    const auto init_stream = [&](FakeDcb& dcb, std::unique_ptr<GVK::DcbStream>& stream) {
        BbGnmHle::SetGnmHleDirectRegsForTest(1);
        BbGnmHle::SetGnmHleRegRunsForTest(1);
        GnmHleDirectState::ResetAllForTest();
        dcb = FakeDcb{};
        dcb.beginptr = reinterpret_cast<u64>(dcb.buf.data());
        dcb.endptr = reinterpret_cast<u64>(dcb.buf.data() + dcb.buf.size());
        dcb.cmdptr = dcb.beginptr;
        stream = std::make_unique<GVK::DcbStream>();
        stream->walk_begin = dcb.beginptr;
        stream->walk_end = dcb.endptr;
        stream->walk_cursor = dcb.beginptr;
        stream->dirty_lines_tracked = true;
        stream->dirty_lines = {0ull, 0ull};
    };

    // (a) IT_NOP + filler prefix must NOT reset dirty_fastpath and must NOT mark dirty_lines.
    {
        GVK::SetHleExactGapsForTest(1);
        FakeDcb dcb{};
        std::unique_ptr<GVK::DcbStream> stream;
        init_stream(dcb, stream);
        // Write 1 type-2 filler dword (0x80000000) + 1 IT_NOP (2 dwords total: header + 1 body word).
        dcb.buf[0] = 0x80000000u; // type-2 filler
        dcb.buf[1] = MakeType3(BbCp::Op::Nop, 1u);
        dcb.buf[2] = 0x12345678u;
        dcb.cmdptr = dcb.beginptr + 3u * 4u;

        GVK::SpanDeltaTracker delta{};
        bool span_open = true;
        bool dirty_fp_valid = true;
        (void)GVK::ConsumeHleStreamExactGapTest(
            *stream, delta, span_open, dirty_fp_valid, reinterpret_cast<u64>(&dcb), dcb.beginptr,
            dcb.cmdptr, false);
        Check(!stream->walk_lost, "exact_gaps: (a) NOP/filler walk not lost");
        Check(span_open, "exact_gaps: (a) span stays open");
        Check(dirty_fp_valid, "exact_gaps: (a) dirty_fastpath survives NOP/filler prefix");
        Check(stream->dirty_lines_tracked, "exact_gaps: (a) dirty_lines_tracked stays true");
        Check(stream->dirty_lines[0] == 0ull && stream->dirty_lines[1] == 0ull,
              "exact_gaps: (a) dirty_lines stays empty after NOP/filler");
    }

    // (a2) With BB_GNM_HLE_EXACT_GAPS=0 rollback, NOP prefix resets dirty_fastpath.
    {
        GVK::SetHleExactGapsForTest(0);
        FakeDcb dcb{};
        std::unique_ptr<GVK::DcbStream> stream;
        init_stream(dcb, stream);
        dcb.buf[0] = MakeType3(BbCp::Op::Nop, 1u);
        dcb.buf[1] = 0u;
        dcb.cmdptr = dcb.beginptr + 2u * 4u;

        GVK::SpanDeltaTracker delta{};
        bool span_open = true;
        bool dirty_fp_valid = true;
        (void)GVK::ConsumeHleStreamExactGapTest(
            *stream, delta, span_open, dirty_fp_valid, reinterpret_cast<u64>(&dcb), dcb.beginptr,
            dcb.cmdptr, false);
        Check(!stream->walk_lost, "exact_gaps: (a2) rollback walk not lost");
        Check(!dirty_fp_valid, "exact_gaps: (a2) rollback resets dirty_fastpath on NOP prefix");
        Check(!stream->dirty_lines_tracked, "exact_gaps: (a2) rollback clears dirty_lines_tracked");
    }

    // (b) Graphics SetShReg / SetContextReg prefix keeps dirty_fastpath and marks only affected lines.
    {
        GVK::SetHleExactGapsForTest(1);
        FakeDcb dcb{};
        std::unique_ptr<GVK::DcbStream> stream;
        init_stream(dcb, stream);
        // SetShReg: VS user data 0..1 (sh_off = 0x4C, 2 regs)
        dcb.buf[0] = MakeType3(BbCp::Op::SetShReg, 3u);
        dcb.buf[1] = 0x4Cu;
        dcb.buf[2] = 0xCAFE0001u;
        dcb.buf[3] = 0xCAFE0002u;
        // SetContextReg: 0xA204 (PA_CL_CLIP_CNTL -> ctx_off = 0x204, 1 reg)
        dcb.buf[4] = MakeType3(BbCp::Op::SetContextReg, 2u);
        dcb.buf[5] = 0x204u;
        dcb.buf[6] = 0x00080000u;
        dcb.cmdptr = dcb.beginptr + 7u * 4u;

        GVK::SpanDeltaTracker delta{};
        bool span_open = true;
        bool dirty_fp_valid = true;
        (void)GVK::ConsumeHleStreamExactGapTest(
            *stream, delta, span_open, dirty_fp_valid, reinterpret_cast<u64>(&dcb), dcb.beginptr,
            dcb.cmdptr, false);
        Check(!stream->walk_lost, "exact_gaps: (b) SetShReg+SetContextReg walk not lost");
        Check(span_open, "exact_gaps: (b) span stays open");
        Check(dirty_fp_valid, "exact_gaps: (b) dirty_fastpath survives gfx SetShReg+SetContextReg");
        Check(stream->dirty_lines_tracked, "exact_gaps: (b) dirty_lines_tracked stays true");

        GVK::DcbStream expected_lines{};
        expected_lines.dirty_lines_tracked = true;
        expected_lines.dirty_lines = {0ull, 0ull};
        expected_lines.MarkDirtyPm4Range(BbCp::Bank::Sh + 0x4Cu, 2u);
        expected_lines.MarkDirtyPm4Range(BbCp::Bank::Context + 0x204u, 1u);
        Check(stream->dirty_lines[0] == expected_lines.dirty_lines[0] &&
                  stream->dirty_lines[1] == expected_lines.dirty_lines[1],
              "exact_gaps: (b) dirty_lines matches exact affected compact lines");
        Check(stream->shadow.reg_array[BbCp::Bank::Sh + 0x4Cu] == 0xCAFE0001u &&
                  stream->shadow.reg_array[0xA204u] == 0x00080000u,
              "exact_gaps: (b) shadow registers updated");
    }

    // (c1) ClearState guarantees dirty_fastpath reset.
    {
        GVK::SetHleExactGapsForTest(1);
        FakeDcb dcb{};
        std::unique_ptr<GVK::DcbStream> stream;
        init_stream(dcb, stream);
        dcb.buf[0] = MakeType3(BbCp::Op::ClearState, 1u);
        dcb.buf[1] = 0u;
        dcb.cmdptr = dcb.beginptr + 2u * 4u;

        GVK::SpanDeltaTracker delta{};
        bool span_open = true;
        bool dirty_fp_valid = true;
        (void)GVK::ConsumeHleStreamExactGapTest(*stream, delta, span_open, dirty_fp_valid,
                                                reinterpret_cast<u64>(&dcb), dcb.beginptr,
                                                dcb.cmdptr, false);
        Check(!span_open, "exact_gaps: (c1) ClearState closes span");
        Check(!dirty_fp_valid, "exact_gaps: (c1) ClearState resets dirty_fastpath");
        Check(!stream->dirty_lines_tracked, "exact_gaps: (c1) ClearState clears dirty_lines_tracked");
    }

    // (c2) Predicated SetShReg guarantees dirty_fastpath reset.
    {
        GVK::SetHleExactGapsForTest(1);
        FakeDcb dcb{};
        std::unique_ptr<GVK::DcbStream> stream;
        init_stream(dcb, stream);
        dcb.buf[0] = MakeType3(BbCp::Op::SetShReg, 2u, /*predicated=*/true);
        dcb.buf[1] = 0x4Cu;
        dcb.buf[2] = 0x11111111u;
        dcb.cmdptr = dcb.beginptr + 3u * 4u;

        GVK::SpanDeltaTracker delta{};
        bool span_open = true;
        bool dirty_fp_valid = true;
        (void)GVK::ConsumeHleStreamExactGapTest(*stream, delta, span_open, dirty_fp_valid,
                                                reinterpret_cast<u64>(&dcb), dcb.beginptr,
                                                dcb.cmdptr, false);
        Check(!dirty_fp_valid, "exact_gaps: (c2) predicated packet resets dirty_fastpath");
        Check(!stream->dirty_lines_tracked,
              "exact_gaps: (c2) predicated packet clears dirty_lines_tracked");
    }

    // (c3) CS SH SetShReg (0x2E00..0x2E80 -> sh_off >= 0x200) guarantees dirty_fastpath reset.
    {
        GVK::SetHleExactGapsForTest(1);
        FakeDcb dcb{};
        std::unique_ptr<GVK::DcbStream> stream;
        init_stream(dcb, stream);
        dcb.buf[0] = MakeType3(BbCp::Op::SetShReg, 2u);
        dcb.buf[1] = 0x200u; // 0x2C00 + 0x200 = 0x2E00 (CS SH)
        dcb.buf[2] = 0x22222222u;
        dcb.cmdptr = dcb.beginptr + 3u * 4u;

        GVK::SpanDeltaTracker delta{};
        bool span_open = true;
        bool dirty_fp_valid = true;
        (void)GVK::ConsumeHleStreamExactGapTest(*stream, delta, span_open, dirty_fp_valid,
                                                reinterpret_cast<u64>(&dcb), dcb.beginptr,
                                                dcb.cmdptr, false);
        Check(!dirty_fp_valid, "exact_gaps: (c3) CS SH SetShReg resets dirty_fastpath");
        Check(!stream->dirty_lines_tracked,
              "exact_gaps: (c3) CS SH SetShReg clears dirty_lines_tracked");
    }

    GVK::SetHleExactGapsForTest(-1);
}

} // namespace

int main() {
    TestExactGaps();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_hle_exact_gaps_and_stage_reuse\n");
    return 0;
}

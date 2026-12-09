// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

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

void TestGnmHleRegRunsEquivalence() {
    using BbGnmHle::GnmHleDirectState;
    struct FakeDcb {
        u64 beginptr = 0;
        u64 endptr = 0;
        u64 cmdptr = 0;
        std::array<u32, 4096> buf{};
    };
    struct RunResult {
        std::unique_ptr<GVK::DcbStream> stream;
        GVK::SpanDeltaTracker delta{};
        bool span_open_after_regs = true;
        bool span_open_after_break = true;
        bool span_open_after_cs = true;
        bool ok1 = false;
        bool ok2 = false;
        bool ok3 = false;
    };

    const auto run_sequence = [&](int reg_runs_mode) -> RunResult {
        BbGnmHle::SetGnmHleDirectRegsForTest(1);
        BbGnmHle::SetGnmHleRegRunsForTest(reg_runs_mode);
        GnmHleDirectState::ResetAllForTest();

        FakeDcb dcb{};
        dcb.beginptr = reinterpret_cast<u64>(dcb.buf.data());
        dcb.endptr = reinterpret_cast<u64>(dcb.buf.data() + dcb.buf.size());
        dcb.cmdptr = dcb.beginptr;
        const u64 dcb_ptr = reinterpret_cast<u64>(&dcb);

        RunResult res{};
        res.stream = std::make_unique<GVK::DcbStream>();
        res.stream->walk_begin = dcb.beginptr;
        res.stream->walk_end = dcb.endptr;
        res.stream->walk_cursor = dcb.beginptr;

        // Phase A: VS/PS user data runs + single context regs + 0xA204 clip space + special ops
        const u32 vs_ud[8] = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u};
        const u32 ps_ud[4] = {0xAAu, 0xBBu, 0xCCu, 0xDDu};
        GnmHleDirectState::OnSetShaderUserData(dcb_ptr, 2u, 0u, vs_ud, 8u, 40u);
        dcb.cmdptr += 40u;
        GnmHleDirectState::OnSetShaderUserData(dcb_ptr, 1u, 2u, ps_ud, 4u, 24u);
        dcb.cmdptr += 24u;
        GnmHleDirectState::OnSetContextReg(dcb_ptr, 0xA204u, 0x00080000u, 12u); // bit 19 = 1
        dcb.cmdptr += 12u;
        GnmHleDirectState::OnSetContextReg(dcb_ptr, 0xA205u, 0x12345678u, 12u); // coalesces with A204
        dcb.cmdptr += 12u;
        GnmHleDirectState::OnSetIndexBuffer(dcb_ptr, 0x00000005CAFE0000ull, 12u);
        dcb.cmdptr += 12u;
        GnmHleDirectState::OnSetIndexSize(dcb_ptr, 1u, 8u);
        dcb.cmdptr += 8u;
        GnmHleDirectState::OnSetNumInstances(dcb_ptr, 3u, 8u);
        dcb.cmdptr += 8u;
        GnmHleDirectState::OnAdvanceNoReg(dcb_ptr, 8u, /*is_strmout_flush=*/true);
        dcb.cmdptr += 8u;
        // Overflow > kInlineWrites (192): write 220 context regs in chunks of 20
        for (u32 base = 0; base < 220u; base += 20u) {
            std::array<u32, 20> vals{};
            for (u32 i = 0; i < 20u; ++i) {
                vals[i] = 0x1000u + base + i;
            }
            GnmHleDirectState::OnSetContextRegRange(dcb_ptr, 0xA400u + base, vals.data(), 20u,
                                                    88u);
            dcb.cmdptr += 88u;
        }
        bool span_open = true;
        res.ok1 = GVK::ConsumeHleStreamForTest(*res.stream, res.delta, span_open, dcb_ptr,
                                               dcb.beginptr, dcb.cmdptr, false);
        res.span_open_after_regs = span_open;

        // Phase B: breaks_span_word in the middle of a contiguous run (0xA2AD..0xA2B0 with db_dirty)
        std::array<u32, 16> db_target{};
        db_target[0] = 0x1000u;
        db_target[6] = 0x00000000u;
        db_target[10] = 0x5555u;
        db_target[11] = 0x6666u;
        GnmHleDirectState::OnSetDepthRenderTarget(dcb_ptr, db_target.data(), 64u);
        dcb.cmdptr += 64u;
        const u32 mid_break_run[4] = {0x111u, 0x222u, 0x7777u, 0x333u};
        GnmHleDirectState::OnSetContextRegRange(dcb_ptr, 0xA2ADu, mid_break_run, 4u, 24u);
        dcb.cmdptr += 24u;
        span_open = true;
        res.ok2 = GVK::ConsumeHleStreamForTest(*res.stream, res.delta, span_open, dcb_ptr,
                                               dcb.beginptr, dcb.cmdptr, false);
        res.span_open_after_break = span_open;

        // Phase C: CS SH regs 0x2E00..0x2E50
        const u32 cs_vals[4] = {0xDEADBEEFu, 0xCAFEBABEu, 0x11223344u, 0x55667788u};
        GnmHleDirectState::OnSetContextRegRange(dcb_ptr, 0x2E00u, cs_vals, 4u, 24u);
        dcb.cmdptr += 24u;
        const u32 cs_ud[4] = {0xA1u, 0xB2u, 0xC3u, 0xD4u};
        GnmHleDirectState::OnSetShaderUserData(dcb_ptr, 0u, 0u, cs_ud, 4u, 24u);
        dcb.cmdptr += 24u;
        span_open = true;
        res.ok3 = GVK::ConsumeHleStreamForTest(*res.stream, res.delta, span_open, dcb_ptr,
                                               dcb.beginptr, dcb.cmdptr, false);
        res.span_open_after_cs = span_open;

        // Phase D: overflow inline_runs (>96 runs with <192 values) + duplicate register overwrites
        for (u32 i = 0; i < 110u; ++i) {
            GnmHleDirectState::OnSetContextReg(dcb_ptr, 0xA100u + i * 2u, 0x7000u + i, 12u);
            dcb.cmdptr += 12u;
        }
        // Overwrite same register twice in a row, and overwrite inside a prior range.
        GnmHleDirectState::OnSetContextReg(dcb_ptr, 0xA1F0u, 0x11111111u, 12u);
        dcb.cmdptr += 12u;
        GnmHleDirectState::OnSetContextReg(dcb_ptr, 0xA1F0u, 0x22222222u, 12u);
        dcb.cmdptr += 12u;
        const u32 range_vals[4] = {0x10u, 0x20u, 0x30u, 0x40u};
        GnmHleDirectState::OnSetContextRegRange(dcb_ptr, 0xA1E0u, range_vals, 4u, 24u);
        dcb.cmdptr += 24u;
        GnmHleDirectState::OnSetContextReg(dcb_ptr, 0xA1E1u, 0x99999999u, 12u);
        dcb.cmdptr += 12u;
        span_open = true;
        const bool ok4 = GVK::ConsumeHleStreamForTest(*res.stream, res.delta, span_open, dcb_ptr,
                                                      dcb.beginptr, dcb.cmdptr, false);
        res.ok3 = res.ok3 && ok4;

        return res;
    };

    const RunResult r0 = run_sequence(0);
    const RunResult r1 = run_sequence(1);

    Check(r0.ok1 == r1.ok1 && r0.ok2 == r1.ok2 && r0.ok3 == r1.ok3,
          "HLE reg runs: ConsumeHleStreamForTest return values match");
    Check(r0.span_open_after_regs == r1.span_open_after_regs &&
              r0.span_open_after_break == r1.span_open_after_break &&
              r0.span_open_after_cs == r1.span_open_after_cs,
          "HLE reg runs: span open/close behavior matches");
    bool regs_equal = true;
    for (u32 i = 0; i < Gcn::Regs::NumRegs; ++i) {
        if (r0.stream->shadow.reg_array[i] != r1.stream->shadow.reg_array[i]) {
            regs_equal = false;
            break;
        }
    }
    Check(regs_equal, "HLE reg runs: shadow.reg_array is bit-identical");
    Check(r0.stream->known.pages == r1.stream->known.pages,
          "HLE reg runs: known.pages is bit-identical");
    Check(r0.stream->has_clip_space == r1.stream->has_clip_space &&
              r0.stream->last_clip_space == r1.stream->last_clip_space &&
              r0.stream->last_clip_space == 1u,
          "HLE reg runs: last_clip_space matches");
    Check(r0.delta.pending_has_index_base == r1.delta.pending_has_index_base &&
              r0.delta.pending_index_base == r1.delta.pending_index_base &&
              r0.delta.pending_strmout_flush == r1.delta.pending_strmout_flush &&
              r0.delta.pending_has_target_hint_reg == r1.delta.pending_has_target_hint_reg &&
              r0.delta.pending_extents.size() == r1.delta.pending_extents.size(),
          "HLE reg runs: delta index_base, strmout_flush, target_hint, and extents match");
    Check(r0.delta.pending_writes == r1.delta.pending_writes,
          "HLE reg runs: delta pending_writes are bit-identical");
    Check(r1.stream->shadow.reg_array[0xA1F0u] == 0x22222222u &&
              r1.stream->shadow.reg_array[0xA1E1u] == 0x99999999u,
          "HLE reg runs: duplicate register overwrites keep last-write-wins value");

    BbGnmHle::SetGnmHleDirectRegsForTest(-1);
    BbGnmHle::SetGnmHleRegRunsForTest(-1);
    GnmHleDirectState::ResetAllForTest();
}

void TestFrameFatesFormattingAndDefaults() {
    Check(!GVK::FrameFatesEnabled(), "BB_GAME_VK_FRAME_FATES is off by default");
    Check(GVK::FrameFatesMinNonSpan() == 150u,
          "BB_GAME_VK_FRAME_FATES_MIN_NONSPAN defaults to 150");
    GVK::FrameFatesSnapshot snap{};
    snap.frame = 42;
    snap.frame_ms = 13.75;
    snap.gpucomm_ms = 11.20;
    snap.span_draws = 900;
    snap.non_span_draws = 374;
    snap.rec_pipe = 12;
    snap.close_reasons[1] = 3; // close_BreaksReg
    snap.exec_epoch = 2;
    const std::string line = GVK::FormatFrameFatesLine(snap);
    Check(line.find("frame=42") != std::string::npos &&
              line.find("non_span=374") != std::string::npos &&
              line.find("rec_pipe=12") != std::string::npos &&
              line.find("close_BreaksReg=3") != std::string::npos &&
              line.find("exec_epoch=2") != std::string::npos &&
              line.find("rec_env=") == std::string::npos,
          "FormatFrameFatesLine includes non-zero deltas and omits zero fields");

    // Verify Report() counter reset does not cause OnFrameFatesBoundary() to undercount next frame.
    (void)GVK::StepFrameFatesForTest(1u, 0u, 0u, 0u, false); // initialize baseline
    const GVK::FrameFatesSnapshot f2 = GVK::StepFrameFatesForTest(2u, 2u, 5u, 3u, false);
    Check(f2.exec_epoch == 2u && f2.rec_pipe == 5u && f2.spans_evicted == 3u,
          "StepFrameFatesForTest captures pre-report deltas");
    (void)GVK::StepFrameFatesForTest(3u, 0u, 0u, 0u, true); // simulate Report() exchange(0)
    const GVK::FrameFatesSnapshot f4 = GVK::StepFrameFatesForTest(4u, 2u, 5u, 3u, false);
    Check(f4.exec_epoch == 2u && f4.rec_pipe == 5u && f4.spans_evicted == 3u,
          "StepFrameFatesForTest preserves deltas after Report() reset");
}
} // namespace

int main() {
    TestGnmHleRegRunsEquivalence();
    TestFrameFatesFormattingAndDefaults();
    if (g_failures != 0) {
        std::fprintf(stderr, "hle-reg-runs-and-obs-test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("hle-reg-runs-and-obs-test: ALL checks PASSED\n");
    return EXIT_SUCCESS;
}

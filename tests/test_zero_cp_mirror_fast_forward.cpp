// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Stage 4 Part 2 (`P2-1`) live integration test: verifies bit-exact cross-submission mirror
// equivalence and ticket eviction between `ZeroCp::AssembleSubmissionPlan` +
// `BbGameAsync::FastForwardFromZeroCp` / `BbGnmReady::FastForwardFromZeroCp` (`Mode::Off` and
// multi-threaded `BbGnmReadyQueue::Mode::Async`) versus full PM4 `ObserveSubmission` scans,
// plus non-destructive fallback when an uncovered/new-shader draw triggers Stage A compilation.

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cp/zero_cp_assembler.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_queue.h"

namespace BbGnmHooks {
std::uint32_t WriterOffset(std::uintptr_t) { return 0; }
const char* FunctionDesc(std::uint64_t) { return ""; }
} // namespace BbGnmHooks

namespace {

int StubZero() { return 0; }
int StubOne() { return 1; }
std::uint64_t StubU64Zero() { return 0; }
int StubCovered(std::uint64_t) { return 1; }

void StubCensusNoStage(std::uint64_t, std::uint64_t) {}
void StubCensusNoCand(std::uint64_t, std::uint32_t, std::uint64_t) {}
void StubNoop() {}

void InstallTestCoreApi() {
    if (BinePs4::CoreApi() != nullptr) {
        return;
    }
    static BineReadyOps s_ready_ops = [] {
        BineReadyOps r{};
        r.struct_size = sizeof(BineReadyOps);
        r.ready_wanted = &StubOne;
        r.ready_images_wanted = &StubOne;
        r.ready_geom_tess_wanted = &StubOne;
        r.non_ready_admit_wanted = &StubZero;
        r.index_on_workers_wanted = &StubZero;
        r.scene_mip_bias_active = &StubZero;
        r.traps_enabled = &StubZero;
        r.census_enabled = &StubZero;
        r.census_note_no_stage_header = &StubCensusNoStage;
        r.census_note_no_candidate = &StubCensusNoCand;
        r.census_report = &StubNoop;
        r.traps_report = &StubNoop;
        r.context_unavailable = &StubZero;
        r.invalidation_epoch = &StubU64Zero;
        r.is_published_seq_covered = &StubCovered;
        return r;
    }();
    static BineGameVkDirectOps s_gvd_ops = [] {
        BineGameVkDirectOps g{};
        g.struct_size = sizeof(BineGameVkDirectOps);
        g.on_demand_admit_enabled = &StubZero;
        return g;
    }();
    static BineCoherenceOps s_coh_ops = [] {
        BineCoherenceOps c{};
        c.struct_size = sizeof(BineCoherenceOps);
        return c;
    }();
    static BineCoreApi s_core_api = [] {
        BineCoreApi a{};
        a.struct_size = sizeof(BineCoreApi);
        a.coherence_ops = &s_coh_ops;
        a.ready_ops = &s_ready_ops;
        a.game_vk_ops = &s_gvd_ops;
        return a;
    }();
    BinePs4::SetCoreApi(&s_core_api);
}

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using BbCp::Op;
using namespace BbCp::ZeroCp;

void EmitPkt(std::vector<u32>& out, Op op, std::initializer_list<u32> body) {
    const auto bw = static_cast<u32>(body.size());
    assert(bw >= 1u);
    out.push_back((3u << 30) | (((bw - 1u) & 0x3FFFu) << 16) | (u32(op) << 8));
    out.insert(out.end(), body.begin(), body.end());
}

bool PeekReadyLibBridge(void* /*ctx*/, u64 guest_va) noexcept {
    return BbGnmReady::IsLibSetReg(guest_va);
}

void TestBitExactEquivalenceAgainstFullObserveSubmission() {
    std::vector<u32> ib;
    EmitPkt(ib, Op::SetShReg, {0x004Cu, 0xCAFE1000u, 0xCAFE1001u}); // VS UD[0..1]
    const u64 ib_va = reinterpret_cast<u64>(ib.data());

    alignas(64) std::array<u32, 8> cond_mem{};
    cond_mem[0] = 0u; // Skipped COND_EXEC
    const u64 cond_va = reinterpret_cast<u64>(cond_mem.data());

    std::vector<u32> dcb;
    EmitPkt(dcb, Op::ClearState, {0u});
    const u32 sp_start = u32(dcb.size());
    const u32 ps_off = u32(dcb.size());
    EmitPkt(dcb, Op::SetShReg,
            {0x0008u, 0x00123400u, 0u, 0x000C0000u, 0x00000004u, 0xAAAA0011u, 0xAAAA0022u});
    EmitPkt(dcb, Op::SetContextReg, {0x02A8u, 5u, 9u});
    EmitPkt(dcb, Op::DrawIndexAuto, {3u, 0x2u});
    const u32 sp_dwords = u32(dcb.size()) - sp_start;

    EmitPkt(dcb, Op::SetContextReg, {0x02D5u, 0x61u});
    EmitPkt(dcb, Op::IndirectBuffer, {u32(ib_va), u32(ib_va >> 32), u32(ib.size())});
    std::vector<u32> skipped;
    EmitPkt(skipped, Op::SetShReg, {0x000Cu, 0xBAD0BAD0u});
    EmitPkt(dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, u32(skipped.size())});
    dcb.insert(dcb.end(), skipped.begin(), skipped.end());

    const u64 dcb_va = reinterpret_cast<u64>(dcb.data());
    const u64 ps_ticket = dcb_va + u64(ps_off) * 4u;
    const u64 end_ticket = dcb_va + u64(dcb.size()) * 4u;

    // 1) Reference run: full PM4 `ObserveSubmission` on both `BbGameAsync` and `BbGnmReady`.
    BbGameAsync::ResetForTest();
    BbGameAsync::SetModeForTest(BbGameAsync::Mode::On);
    BbGnmReady::ResetForTest();
    BbGnmReady::SetWantedForTest(1);
    BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
    BbGnmReady::NoteLibSetReg(ps_ticket);
    BbGnmReady::NoteLibSetReg(ib_va);
    BbGnmReady::NoteLibSetReg(end_ticket);

    BbGameAsync::ObserveSubmission(dcb.data(), dcb.size(), dcb_va, 10u);
    BbGnmReady::ObserveSubmission(dcb.data(), dcb.size(), dcb_va, 10u);

    std::array<u32, 512> ref_async_sh{};
    std::array<bool, 512> ref_async_valid{};
    for (u32 i = 0; i < 512u; ++i) {
        ref_async_valid[i] = BbGameAsync::GetSubmissionMirrorShForTest(i, ref_async_sh[i]);
    }
    u32 ref_step0 = 0, ref_step1 = 0;
    assert(BbGameAsync::GetSubmissionMirrorStepRateForTest(0u, ref_step0));
    assert(BbGameAsync::GetSubmissionMirrorStepRateForTest(1u, ref_step1));

    std::array<u32, 512> ref_rdy_sh{};
    std::array<bool, 512> ref_rdy_valid{};
    u16 ref_ps_lib = 0, ref_vs_lib = 0;
    u32 ref_stage_en = 0;
    bool ref_stage_known = false, ref_rollover = false;
    for (u32 i = 0; i < 512u; ++i) {
        ref_rdy_valid[i] = BbGnmReady::GetMirrorStateForTest(
            i, ref_rdy_sh[i], ref_ps_lib, ref_vs_lib, ref_stage_en, ref_stage_known, ref_rollover);
    }
    assert(!BbGnmReady::IsLibSetReg(ps_ticket));
    assert(!BbGnmReady::IsLibSetReg(ib_va));
    assert(!BbGnmReady::IsLibSetReg(end_ticket));

    // 2) Zero-CP fast-forward run: `AssembleSubmissionPlan` + `FastForwardFromZeroCp`.
    BbGameAsync::ResetForTest();
    BbGameAsync::SetModeForTest(BbGameAsync::Mode::On);
    BbGnmReady::ResetForTest();
    BbGnmReady::SetWantedForTest(1);
    BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
    BbGnmReady::NoteLibSetReg(ps_ticket);
    BbGnmReady::NoteLibSetReg(ib_va);
    BbGnmReady::NoteLibSetReg(end_ticket);

    std::vector<ZeroCpSpanSlice> spans = {
        {.dcb_off = sp_start, .dwords = sp_dwords, .draws = 1u, .flags = 0u},
    };
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_indirect_buffers = true;
    opts.allow_cond_exec = true;
    opts.max_guest_va_bits = 48;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.peek_lib_set_reg = &PeekReadyLibBridge;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(dcb_va, dcb, {}, spans, {}, ce, opts, plan);
    assert(plan.Covered() && plan.mirror_summary.valid);
    assert(BbGnmReady::IsLibSetReg(ps_ticket));
    assert(BbGnmReady::IsLibSetReg(ib_va));
    assert(BbGnmReady::IsLibSetReg(end_ticket));

    BbGameAsync::FastForwardFromZeroCp(plan.mirror_summary);
    BbGnmReady::FastForwardFromZeroCp(plan.mirror_summary, plan.lib_set_reg_tickets, 10u);

    assert(!BbGnmReady::IsLibSetReg(ps_ticket));
    assert(!BbGnmReady::IsLibSetReg(ib_va));
    assert(!BbGnmReady::IsLibSetReg(end_ticket));

    for (u32 i = 0; i < 512u; ++i) {
        u32 got_async = 0;
        const bool got_async_v = BbGameAsync::GetSubmissionMirrorShForTest(i, got_async);
        assert(got_async_v == ref_async_valid[i]);
        assert(got_async == ref_async_sh[i]);

        u32 got_rdy = 0, got_st_en = 0;
        u16 got_ps_l = 0, got_vs_l = 0;
        bool got_st_k = false, got_roll = false;
        const bool got_rdy_v = BbGnmReady::GetMirrorStateForTest(
            i, got_rdy, got_ps_l, got_vs_l, got_st_en, got_st_k, got_roll);
        assert(got_rdy_v == ref_rdy_valid[i]);
        assert(got_rdy == ref_rdy_sh[i]);
        if (i == 0u) {
            assert(got_ps_l == ref_ps_lib);
            assert(got_vs_l == ref_vs_lib);
            assert(got_st_en == ref_stage_en);
            assert(got_st_k == ref_stage_known);
            assert(got_roll == ref_rollover);
        }
    }
    u32 got_s0 = 0, got_s1 = 0;
    assert(BbGameAsync::GetSubmissionMirrorStepRateForTest(0u, got_s0) && got_s0 == ref_step0);
    assert(BbGameAsync::GetSubmissionMirrorStepRateForTest(1u, got_s1) && got_s1 == ref_step1);
}

void TestAsyncQueueSerializationAndInterleavedNewShaderFallback() {
    BbGameAsync::ResetForTest();
    BbGameAsync::SetModeForTest(BbGameAsync::Mode::On);
    BbGnmReady::ResetForTest();
    BbGnmReady::SetWantedForTest(1);
    BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Async);

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.max_guest_va_bits = 48;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.peek_lib_set_reg = &PeekReadyLibBridge;

    // Submission 1 (stamp 50, Covered Zero-CP): ClearState + PS UD[0] + rollover ticket at end.
    std::vector<u32> sub1;
    EmitPkt(sub1, Op::ClearState, {0u});
    const u32 sp1_off = u32(sub1.size());
    EmitPkt(sub1, Op::SetShReg, {0x000Cu, 0x11112222u});
    EmitPkt(sub1, Op::DrawIndexAuto, {3u, 0x2u});
    const u32 sp1_dw = u32(sub1.size()) - sp1_off;
    const u64 sub1_va = reinterpret_cast<u64>(sub1.data());
    BbGnmReady::NoteLibSetReg(sub1_va + u64(sp1_off) * 4u);
    BbGnmReady::NoteLibSetReg(sub1_va + u64(sub1.size()) * 4u);

    std::vector<ZeroCpSpanSlice> spans1 = {{sp1_off, sp1_dw, 1u, 0u}};
    AssembledSubmissionPlan plan1{};
    AssembleSubmissionPlan(sub1_va, sub1, {}, spans1, {}, ce, opts, plan1);
    assert(plan1.Covered());
    BbGameAsync::FastForwardFromZeroCp(plan1.mirror_summary);
    BbGnmReady::FastForwardFromZeroCp(plan1.mirror_summary, plan1.lib_set_reg_tickets, 50u);

    // Submission 2 (stamp 51, Uncovered new-shader draw):
    std::vector<u32> sub2;
    EmitPkt(sub2, Op::Nop, {0u});
    EmitPkt(sub2, Op::SetShReg, {0x004Cu, 0x33334444u}); // VS UD[0] via rollover from sub1!
    const u32 vs_ud1_off = u32(sub2.size());
    EmitPkt(sub2, Op::SetShReg, {0x004Du, 0x55556666u}); // VS UD[1] via direct libGnm ticket!
    EmitPkt(sub2, Op::DrawIndexAuto, {6u, 0x2u});         // Uncovered new-shader draw!
    const u64 sub2_va = reinterpret_cast<u64>(sub2.data());
    const u64 vs_ud1_ticket = sub2_va + u64(vs_ud1_off) * 4u;
    BbGnmReady::NoteLibSetReg(vs_ud1_ticket);

    AssembledSubmissionPlan plan2{};
    AssembleSubmissionPlan(sub2_va, sub2, {}, {}, {}, ce, opts, plan2);
    assert(!plan2.Covered() && plan2.uncovered == UncoveredReason::UncoveredDraw);
    assert(BbGnmReady::IsLibSetReg(vs_ud1_ticket));

    BbGameAsync::ObserveSubmission(sub2.data(), sub2.size(), sub2_va, 51u);
    BbGnmReady::ObserveSubmission(sub2.data(), sub2.size(), sub2_va, 51u);
    assert(BbGnmReadyQueue::WaitForStamp(51u));

    u32 ps_ud0 = 0, vs_ud0 = 0, vs_ud1 = 0, st_en = 0;
    u16 ps_lib = 0, vs_lib = 0;
    bool st_k = false, roll = false;
    assert(BbGnmReady::GetMirrorStateForTest(0x0Cu, ps_ud0, ps_lib, vs_lib, st_en, st_k, roll));
    assert(BbGnmReady::GetMirrorStateForTest(0x4Cu, vs_ud0, ps_lib, vs_lib, st_en, st_k, roll));
    assert(BbGnmReady::GetMirrorStateForTest(0x4Du, vs_ud1, ps_lib, vs_lib, st_en, st_k, roll));
    assert(ps_ud0 == 0x11112222u);
    assert(vs_ud0 == 0x33334444u);
    assert(vs_ud1 == 0x55556666u);
    assert((ps_lib & 1u) != 0u);
    assert((vs_lib & 3u) == 3u);
    assert(BbGnmReady::GetSummary().rollover_set_regs >= 1u);

    BbGnmReadyQueue::DrainForTest();
    BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
    BbGnmReady::SetWantedForTest(0);
    BbGnmReady::ResetForTest();
    BbGameAsync::SetModeForTest(BbGameAsync::Mode::Off);
    BbGameAsync::ResetForTest();
}

} // namespace

int main() {
    InstallTestCoreApi();
    TestBitExactEquivalenceAgainstFullObserveSubmission();
    TestAsyncQueueSerializationAndInterleavedNewShaderFallback();
    std::puts("PASS: zero-cp-mirror-fast-forward-test");
    return 0;
}

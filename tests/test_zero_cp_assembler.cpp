// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone CPU unit tests for `gpu/cp/zero_cp_assembler.{h,cpp}` (Steps 3–4 of ZERO_CP_PLAN.md).

#include "cp/zero_cp_assembler.h"
#include "shim/bb_env.h"

#include <array>
#include <cassert>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace BbCp;
using namespace BbCp::ZeroCp;
using u8 = std::uint8_t;
using u16 = std::uint16_t;

constexpr u32 Type3(Op op, u32 body_words, bool predicated = false) {
    return 0xC0000000u | (((body_words - 1u) & 0x3FFFu) << 16) | (u32(op) << 8) |
           (predicated ? 1u : 0u);
}

void EmitPkt(std::vector<u32>& buf, Op op, std::initializer_list<u32> body,
             bool predicated = false) {
    buf.push_back(Type3(op, static_cast<u32>(body.size()), predicated));
    for (u32 w : body) {
        buf.push_back(w);
    }
}

void TestClearReset(u32* regs, std::size_t count, void*) {
    std::memset(regs, 0, count * sizeof(u32));
    if (count >= Bank::End) {
        regs[0xA00Du] = 0x40004000u;
        regs[0xA081u] = 0x80000000u;
        regs[0xA082u] = 0x40004000u;
        regs[0xA083u] = 0xDEADBEEFu;
        for (u32 rect = 0; rect < 4u; ++rect) regs[0xA085u + rect * 2u] = 0x40004000u;
        regs[0xA08Cu] = 0xAA99AAAAu;
        regs[0xA08Eu] = 0xDEADBEEFu;
        regs[0xA08Fu] = 0xDEADBEEFu;
        regs[0xA090u] = 0x80000000u;
        regs[0xA091u] = 0x40004000u;
        for (u32 vp = 0; vp < 16u; ++vp) {
            regs[0xA094u + vp * 2u] = 0x80000000u;
            regs[0xA095u + vp * 2u] = 0x40004000u;
            regs[0xA0B5u + vp * 2u] = 0x3F800000u;
        }
        regs[0xA0D4u] = 0x2A00161Au;
        regs[0xA1B6u] = 0x00000002u;
        regs[0xA204u] = 0x00090000u;
        regs[0xA205u] = 0x00000004u;
        regs[0xA295u] = 0x00000100u;
        regs[0xA296u] = 0x00000080u;
        regs[0xA297u] = 0x00000002u;
        regs[0xA2AAu] = 0x00001000u;
        regs[0xA2F7u] = 0x00001000u;
        regs[0xA2F9u] = 0x00000005u;
        for (u32 adj = 0; adj < 4u; ++adj) regs[0xA2FAu + adj] = 0x3F800000u;
        regs[0xA316u] = 0x0000000Eu;
        regs[0xA317u] = 0x00000010u;
    }
}

// Independent packet-by-packet reference interpreter matching `CommandProcessor::Graphics` +
// `CommandProcessor::RunConstantEngine` to verify 100% state conservation across all 5 domains.
void ReferenceExecute(std::span<const u32> dcb, std::span<const u32> ccb,
                      std::array<u32, Bank::End>& regs,
                      std::array<u32, 80>& cs_words,
                      std::array<u32, 8>& cb_extents,
                      u32& db_extent,
                      u64& indirect_args_addr,
                      ZeroCpCeState& ce) {
    ce.ce_count = 0;
    ce.de_count = 0;
    std::size_t ce_pc = 0;

    auto step_ce = [&]() {
        while (ce_pc < ccb.size()) {
            const u32 hdr = ccb[ce_pc];
            if ((hdr >> 30) == 2u) {
                ++ce_pc;
                continue;
            }
            assert((hdr >> 30) == 3u);
            const Header h{hdr};
            const u32 bw = h.BodyWords();
            const u32* b = ccb.data() + ce_pc + 1u;
            switch (h.Opcode()) {
            case Op::Nop:
                break;
            case Op::SetBase:
                if ((b[0] & 0xFu) == 2u) {
                    ce.ce_dst_base = (u64(b[1]) & ~0x3ull) | ((u64(b[2]) & 0xFFFFull) << 32);
                }
                break;
            case Op::WriteConstRam:
                std::memcpy(ce.constant_ram.data() + (b[0] & 0xFFFFu), b + 1u, (bw - 1u) * 4u);
                break;
            case Op::DumpConstRam:
            case Op::DumpConstRamOffset:
                break;
            case Op::IncrementCeCounter:
                ++ce.ce_count;
                break;
            case Op::WaitOnDeCounterDiff: {
                const u32 ahead = ce.ce_count - ce.de_count;
                if (static_cast<std::int32_t>(ahead) >= 0 && ahead >= b[0]) {
                    return;
                }
                break;
            }
            default:
                assert(false && "unexpected CCB op in reference");
            }
            ce_pc += 1u + bw;
        }
    };

    step_ce();

    std::size_t i = 0;
    while (i < dcb.size()) {
        const u32 hdr = dcb[i];
        if ((hdr >> 30) == 2u) {
            ++i;
            continue;
        }
        assert((hdr >> 30) == 3u);
        const Header h{hdr};
        const u32 bw = h.BodyWords();
        const u32* b = dcb.data() + i + 1u;
        const Op op = h.Opcode();

        switch (op) {
        case Op::ClearState:
            TestClearReset(regs.data(), regs.size(), nullptr);
            break;
        case Op::SetConfigReg:
        case Op::SetContextReg:
        case Op::SetShReg:
        case Op::SetUconfigReg: {
            const u32 off = b[0] & 0xFFFFu;
            const u32 cnt = bw - 1u;
            if (op == Op::SetShReg && off >= 0x200u && off <= 0x250u) {
                std::memcpy(&cs_words[off - 0x200u], b + 1u, cnt * 4u);
                break;
            }
            const u32 bank = op == Op::SetConfigReg    ? Bank::Config
                             : op == Op::SetContextReg ? Bank::Context
                             : op == Op::SetShReg      ? Bank::Sh
                                                       : Bank::Uconfig;
            std::memcpy(&regs[bank + off], b + 1u, cnt * 4u);
            if (op == Op::SetContextReg) {
                const u32 reg = Bank::Context + off;
                const u32* values = b + 1u;
                if (reg >= 0xA318u && reg < 0xA318u + 8u * 0xFu && (reg - 0xA318u) % 0xFu == 0u) {
                    const u32 slot = (reg - 0xA318u) / 0xFu;
                    if (cnt == 0x0Eu || cnt == 0x0Du || cnt == 0x0Bu) {
                        assert(values[cnt] == 0xC0001000u);
                        cb_extents[slot] = values[cnt + 1u];
                    } else {
                        cb_extents[slot] = 0u;
                    }
                } else if (reg == 0xA010u) {
                    db_extent = (cnt == 8u) ? values[21] : 0u;
                }
            }
            break;
        }
        case Op::IndexType:
            regs[Reg::VgtDmaIndexType] = b[0];
            break;
        case Op::NumInstances:
            regs[Reg::VgtNumInstances] = b[0];
            break;
        case Op::IndexBase:
            regs[Reg::VgtDmaBase] = b[0];
            regs[Reg::VgtDmaBaseHi] = (regs[Reg::VgtDmaBaseHi] & ~0xFFu) | (b[1] & 0xFFu);
            break;
        case Op::IndexBufferSize:
            regs[Reg::VgtNumIndices] = b[0];
            break;
        case Op::DrawIndex2:
            regs[Reg::VgtDmaMaxSize] = b[0];
            regs[Reg::VgtDmaBase] = b[1];
            regs[Reg::VgtDmaBaseHi] = (regs[Reg::VgtDmaBaseHi] & ~0xFFu) | (b[2] & 0xFFu);
            regs[Reg::VgtNumIndices] = b[3];
            regs[Reg::VgtDrawInitiator] = b[4];
            break;
        case Op::DrawIndexOffset2:
            regs[Reg::VgtDmaMaxSize] = b[0];
            regs[Reg::VgtNumIndices] = b[2];
            regs[Reg::VgtDrawInitiator] = b[3];
            break;
        case Op::DrawIndexAuto:
            regs[Reg::VgtNumIndices] = b[0];
            regs[Reg::VgtDrawInitiator] = b[1];
            break;
        case Op::EventWrite:
            if ((b[0] & 0x3Fu) == Event::SoVgtStreamoutFlush) {
                regs[Reg::CpStrmoutCntl] |= 1u;
            }
            break;
        case Op::SetBase:
            indirect_args_addr = (u64(b[1]) & ~0x3ull) | ((u64(b[2]) & 0xFFFFull) << 32);
            break;
        case Op::DispatchDirect:
            cs_words[1] = b[0];
            cs_words[2] = b[1];
            cs_words[3] = b[2];
            cs_words[0] = b[3];
            break;
        case Op::IncrementDeCounter:
            ++ce.de_count;
            break;
        case Op::WaitOnCeCounter:
            while (ce.ce_count <= ce.de_count && ce_pc < ccb.size()) {
                step_ce();
            }
            break;
        default:
            break;
        }
        i += 1u + bw;
    }

    while (ce_pc < ccb.size()) {
        step_ce();
    }
}

void TestCoveredMultiPassWithVersionedCeAndStateConservation() {
    ResetRecordStateForTest();
    ResetAssemblerStatsForTest();

    alignas(8) u64 guest_fence = 0;
    const auto fence_va = reinterpret_cast<u64>(&guest_fence);
    const u64 ce_ring_va = 0x0000000800100000ull;

    std::vector<u32> ccb;
    EmitPkt(ccb, Op::SetBase, {2u, u32(ce_ring_va), u32(ce_ring_va >> 32)});
    EmitPkt(ccb, Op::WriteConstRam, {0x0040u, 0x11111111u, 0x22222222u});
    EmitPkt(ccb, Op::DumpConstRamOffset, {0x0040u, 2u, 0x100u});
    EmitPkt(ccb, Op::IncrementCeCounter, {0u});
    EmitPkt(ccb, Op::WaitOnDeCounterDiff, {1u});
    EmitPkt(ccb, Op::WriteConstRam, {0x0040u, 0x33333333u, 0x44444444u});
    EmitPkt(ccb, Op::DumpConstRamOffset, {0x0040u, 2u, 0x100u});
    EmitPkt(ccb, Op::IncrementCeCounter, {0u});
    EmitPkt(ccb, Op::WriteConstRam, {0x0080u, 0x99ABCDEFu});

    std::vector<u32> dcb;
    std::vector<DcbNonDrawRecord> hooks;
    std::vector<ZeroCpSpanSlice> spans;

    auto note_hook = [&](NonDrawKind kind, u8 pkt_dw, u16 flags = 0, u64 a0 = 0, u64 a1 = 0,
                         u32 a2 = 0) {
        hooks.push_back(DcbNonDrawRecord{
            .dcb_off = static_cast<u32>(dcb.size()),
            .kind = kind,
            .pkt_dwords = pkt_dw,
            .flags = flags,
            .a0 = a0,
            .a1 = a1,
            .a2 = a2,
            .hook_id = 1u,
        });
    };

    // 1. ClearState + CB0 setup with trailing NOP extent hint (`count_field = 0x0B` = 11 words)
    EmitPkt(dcb, Op::ClearState, {0u});
    EmitPkt(dcb, Op::SetContextReg,
            {0x0318u, 0x00800000u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u});
    dcb.push_back(0xC0001000u);
    dcb.push_back(0x04380780u);

    // 2. WaitOnCe #1 (consumes v1 snapshot)
    note_hook(NonDrawKind::WaitOnCe, 2u);
    EmitPkt(dcb, Op::WaitOnCeCounter, {1u});

    // 3. Span 0: 2 draws + internal register updates + streamout flush
    const u32 span0_start = static_cast<u32>(dcb.size());
    EmitPkt(dcb, Op::IndexType, {1u});
    EmitPkt(dcb, Op::NumInstances, {4u});
    EmitPkt(dcb, Op::DrawIndex2, {64u, 0xABCD0000u, 0x00000005u, 36u, 1u});
    EmitPkt(dcb, Op::SetShReg, {0x004Cu, 0xDEAD0001u, 0xDEAD0002u});
    EmitPkt(dcb, Op::EventWrite, {Event::SoVgtStreamoutFlush});
    EmitPkt(dcb, Op::DrawIndexAuto, {12u, 1u});
    spans.push_back(ZeroCpSpanSlice{
        .dcb_off = span0_start,
        .dwords = static_cast<u32>(dcb.size()) - span0_start,
        .draws = 2u,
    });

    // 4. IncrementDe + WaitOnCe #2 (unblocks CE -> stages v2 snapshot into SAME ring offset!)
    note_hook(NonDrawKind::IncrementDe, 2u);
    EmitPkt(dcb, Op::IncrementDeCounter, {0u});
    note_hook(NonDrawKind::WaitOnCe, 2u);
    EmitPkt(dcb, Op::WaitOnCeCounter, {1u});

    // 5. Span 1: DrawIndexOffset2
    const u32 span1_start = static_cast<u32>(dcb.size());
    EmitPkt(dcb, Op::DrawIndexOffset2, {128u, 6u, 24u, 1u});
    spans.push_back(ZeroCpSpanSlice{
        .dcb_off = span1_start,
        .dwords = static_cast<u32>(dcb.size()) - span1_start,
        .draws = 1u,
    });

    // 6. Compute shader setup + SetBase(indirect) + DispatchDirect
    EmitPkt(dcb, Op::SetShReg, {0x020Cu, 0x00400000u, 0u});
    EmitPkt(dcb, Op::SetBase, {1u, 0x20004000u, 0x00000007u});
    note_hook(NonDrawKind::DispatchDirect, 5u, 0u, u64(16u) | (u64(8u) << 32),
              u64(2u) | (1ull << 32), 2u);
    EmitPkt(dcb, Op::DispatchDirect, {16u, 8u, 2u, 1u});

    // 7. DmaData + EventWriteEop + intra-submission WaitRegMem + PrepareFlip
    note_hook(NonDrawKind::DmaData, 7u, RecFlags::PackDma(0u, 0u, false),
              0x90002000ull, 0x90001000ull, 256u);
    EmitPkt(dcb, Op::DmaData, {0u, 0x90001000u, 0u, 0x90002000u, 0u, 256u});

    note_hook(NonDrawKind::EventWriteEop, 6u, RecFlags::PackEop(2u, 0u),
              fence_va, 0x00000002CAFEBABEull, 4u);
    EmitPkt(dcb, Op::EventWriteEop,
            {0x504u, u32(fence_va), u32((fence_va >> 32) & 0xFFFFu) | (2u << 29),
             0xCAFEBABEu, 0x00000002u});

    note_hook(NonDrawKind::WaitRegMem, 7u, RecFlags::PackWait(2u, true),
              fence_va, u64(0xCAFEBABEu) | (u64(0xFFFFFFFFu) << 32), 10u);
    EmitPkt(dcb, Op::WaitRegMem,
            {0x12u, u32(fence_va), u32(fence_va >> 32), 0xCAFEBABEu, 0xFFFFFFFFu, 10u});

    note_hook(NonDrawKind::PrepareFlip, 3u);
    EmitPkt(dcb, Op::Nop, {0x68750776u, 0u});

    EmitPkt(dcb, Op::SetUconfigReg, {0x007Fu, 0x778899AAu});

    ZeroCpCeState initial_ce{};
    initial_ce.constant_ram[0] = 0x5Au;

    std::array<u32, Bank::End> init_regs{};
    init_regs[Reg::VgtDmaBaseHi] = 0xAB000000u;

    AssembleOptions opts{};
    opts.require_hook_records = true;
    opts.reject_unmet_waits = true;
    opts.initial_vgt_dma_base_hi = init_regs[Reg::VgtDmaBaseHi];
    opts.initial_regs = init_regs.data();
    opts.initial_regs_count = init_regs.size();

    AssembledSubmissionPlan plan{};
    const u64 guest_dcb_va = reinterpret_cast<u64>(dcb.data());
    AssembleSubmissionPlan(guest_dcb_va, dcb, ccb, spans, hooks, initial_ce, opts, plan);

    assert(plan.Covered());
    assert(plan.total_draws == 3u);
    assert(plan.span_draws == 3u);
    assert(plan.ccb_dumps == 2u);
    assert(plan.ccb_staging_bytes.size() == 16u);
    assert(initial_ce.ce_count == 0u && initial_ce.constant_ram[0x40] == 0u);

    u32 snap[4]{};
    std::memcpy(snap, plan.ccb_staging_bytes.data(), sizeof(snap));
    assert(snap[0] == 0x11111111u && snap[1] == 0x22222222u);
    assert(snap[2] == 0x33333333u && snap[3] == 0x44444444u);

    std::vector<PlanOpKind> action_order;
    for (const PlanOp& op : plan.ops) {
        if (op.kind == PlanOpKind::CcbDump || op.kind == PlanOpKind::ExecuteSpan ||
            op.kind == PlanOpKind::DispatchDirect || op.kind == PlanOpKind::DmaData ||
            op.kind == PlanOpKind::EventWriteEop || op.kind == PlanOpKind::WaitRegMem ||
            op.kind == PlanOpKind::PrepareFlip) {
            action_order.push_back(op.kind);
        }
    }
    const std::vector<PlanOpKind> expected_order = {
        PlanOpKind::CcbDump,       PlanOpKind::ExecuteSpan, PlanOpKind::CcbDump,
        PlanOpKind::ExecuteSpan,   PlanOpKind::DispatchDirect, PlanOpKind::DmaData,
        PlanOpKind::EventWriteEop, PlanOpKind::WaitRegMem,  PlanOpKind::PrepareFlip,
    };
    assert(action_order == expected_order);

    std::array<u32, Bank::End> ref_regs = init_regs;
    std::array<u32, Bank::End> zero_regs = init_regs;
    std::array<u32, 80> ref_cs{};
    std::array<u32, 80> zero_cs{};
    std::array<u32, 8> ref_cb{};
    std::array<u32, 8> zero_cb{};
    u32 ref_db = 0, zero_db = 0;
    u64 ref_ind = 0, zero_ind = 0;
    ZeroCpCeState ref_ce = initial_ce;
    ZeroCpCeState zero_ce = initial_ce;

    ReferenceExecute(dcb, ccb, ref_regs, ref_cs, ref_cb, ref_db, ref_ind, ref_ce);
    ReplayPlanState(plan, zero_regs.data(), zero_regs.size(), zero_cs.data(), zero_cs.size(),
                    zero_cb.data(), &zero_db, &zero_ind, &zero_ce, nullptr, nullptr);

    assert(zero_regs == ref_regs);
    assert(zero_cs == ref_cs);
    assert(zero_cb == ref_cb);
    assert(zero_cb[0] == 0x04380780u);
    assert(zero_db == ref_db);
    assert(zero_ind == ref_ind && zero_ind == 0x0000000720004000ull);
    assert(zero_ce.constant_ram == ref_ce.constant_ram);
    assert(zero_ce.ce_dst_base == ref_ce.ce_dst_base);
    assert(zero_ce.ce_count == 2u && zero_ce.de_count == 1u);

    std::vector<u32> sub2_dcb;
    EmitPkt(sub2_dcb, Op::IndexBase, {0x12340000u, 0x77u});
    EmitPkt(sub2_dcb, Op::IndirectBuffer, {0x80000000u, 0u, 16u});

    AssembledSubmissionPlan sub2_plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(sub2_dcb.data()), sub2_dcb, {}, {}, {}, zero_ce,
                           opts, sub2_plan);
    assert(!sub2_plan.Covered());
    assert(sub2_plan.uncovered == UncoveredReason::IndirectBuffer);
}

void TestFallbackVerdictsAndNonBlockingQueue() {
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = true;
    opts.reject_unmet_waits = true;

    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::DrawIndexAuto, {3u, 1u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x1000, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.uncovered == UncoveredReason::UncoveredDraw);
    }

    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::DrawIndexIndirect, {0u, 0u, 0u, 1u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x1000, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.uncovered == UncoveredReason::IndirectDraw);
    }

    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::CondExec, {0x10000u, 0u, 0u, 4u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x1000, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.uncovered == UncoveredReason::CondExec);
    }

    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::SetPredication, {0x20000u, (1u << 16)});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x1000, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.uncovered == UncoveredReason::PredicationActive);
    }

    {
        alignas(8) u64 external_label = 0;
        const u64 va = reinterpret_cast<u64>(&external_label);
        std::vector<u32> dcb;
        std::vector<DcbNonDrawRecord> hooks;
        hooks.push_back(DcbNonDrawRecord{
            .dcb_off = 0,
            .kind = NonDrawKind::WaitRegMem,
            .pkt_dwords = 7u,
            .flags = RecFlags::PackWait(2u, true),
            .a0 = va,
            .a1 = u64(1u) | (u64(0xFFFFFFFFu) << 32),
            .a2 = 10u,
            .hook_id = 1u,
        });
        EmitPkt(dcb, Op::WaitRegMem, {0x12u, u32(va), u32(va >> 32), 1u, 0xFFFFFFFFu, 10u});
        {
            AssembledSubmissionPlan plan{};
            AssembleSubmissionPlan(0x1000, dcb, {}, {}, hooks, ce, opts, plan);
            assert(plan.Covered());
        }
        {
            SetAllowUnmetWaitForTest(false);
            AssembledSubmissionPlan plan{};
            AssembleSubmissionPlan(0x1000, dcb, {}, {}, hooks, ce, opts, plan);
            assert(plan.uncovered == UncoveredReason::UnmetWaitLabel);
            SetAllowUnmetWaitForTest(true);
        }
        {
            std::vector<u32> dcb_cond = dcb;
            EmitPkt(dcb_cond, Op::CondExec, {0x10000u, 0u, 0u, 4u});
            auto opts_cond = opts;
            opts_cond.allow_cond_exec = true;
            AssembledSubmissionPlan plan{};
            AssembleSubmissionPlan(0x1000, dcb_cond, {}, {}, hooks, ce, opts_cond, plan);
            assert(plan.uncovered == UncoveredReason::UnmetWaitLabel);
        }
    }

    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x1000, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.uncovered == UncoveredReason::UncoveredNonDraw);
    }

    {
        std::vector<u32> ccb;
        EmitPkt(ccb, Op::WaitOnDeCounterDiff, {0u});
        EmitPkt(ccb, Op::IncrementCeCounter, {0u});
        std::vector<u32> dcb;
        std::vector<DcbNonDrawRecord> hooks{{
            .dcb_off = 0,
            .kind = NonDrawKind::WaitOnCe,
            .pkt_dwords = 2u,
            .hook_id = 1u,
        }};
        EmitPkt(dcb, Op::WaitOnCeCounter, {1u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x1000, dcb, ccb, {}, hooks, ce, opts, plan);
        assert(plan.uncovered == UncoveredReason::CcbCounterDeadlock);
    }

    {
        ZeroCpSubmitQueue q{2};
        assert(q.MaxDepth() == 2u);
        assert(q.TryEnqueue(AssembledSubmissionPlan{}));
        assert(q.TryEnqueue(AssembledSubmissionPlan{}));
        assert(!q.TryEnqueue(AssembledSubmissionPlan{}));
        assert(q.Pending() == 2u);
        AssembledSubmissionPlan out{};
        assert(q.TryDequeue(out));
        assert(q.Pending() == 1u);
        q.Clear();
        assert(q.Pending() == 0u);
    }
}

} // namespace

void TestWaitRegMemAbove40BitsAndZeroCopyEmptyCcb() {
    ZeroCpCeState ce{};
    ce.ce_dst_base = 0x0000000844000000ull;
    ce.constant_ram[16] = 0xABu;

    AssembleOptions opts{};
    opts.require_hook_records = true;
    opts.reject_unmet_waits = true;
    opts.max_guest_va_bits = 40;
    opts.initial_vgt_dma_base_hi = 0xFE000000u;
    opts.initial_cp_strmout_cntl = 0x00000010u;

    // Unmapped >40-bit (<48-bit) guest address `0x0000015500001000` under PS4 40-bit VA rule
    // (`max_guest_va_bits = 40`) AND non-canonical >=48-bit `0x6875000400000000` under default
    // 48-bit host rule must both pass without dereferencing host memory!
    const u64 high_addr = 0x0000015500001000ull;
    std::vector<u32> dcb;
    std::vector<DcbNonDrawRecord> hooks;

    EmitPkt(dcb, Op::IndexBase, {0x88880000u, 0x12u});
    EmitPkt(dcb, Op::EventWrite, {Event::SoVgtStreamoutFlush});

    hooks.push_back(DcbNonDrawRecord{
        .dcb_off = static_cast<u32>(dcb.size()),
        .kind = NonDrawKind::WaitRegMem,
        .pkt_dwords = 7u,
        .flags = RecFlags::PackWait(2u, true),
        .a0 = high_addr,
        .a1 = u64(1u) | (u64(0xFFFFFFFFu) << 32),
        .a2 = 10u,
        .hook_id = 1u,
    });
    EmitPkt(dcb, Op::WaitRegMem,
            {0x12u, u32(high_addr), u32(high_addr >> 32), 1u, 0xFFFFFFFFu, 10u});

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(0x2000, dcb, {}, {}, hooks, ce, opts, plan);
    assert(plan.Covered());
    // Empty CCB must allocate zero 48 KiB CE RAM copy (`final_ce_ram == nullptr`).
    assert(!plan.final_ce_ram);
    assert(plan.final_ce_dst_base == ce.ce_dst_base);
    assert(plan.final_vgt_dma_base_hi == 0xFE000012u);
    assert(plan.final_cp_strmout_cntl == 0x00000011u);

    ZeroCpCeState replayed_ce = ce;
    ReplayPlanState(plan, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, &replayed_ce);
    assert(replayed_ce.constant_ram[16] == 0xABu);
    assert(replayed_ce.ce_dst_base == ce.ce_dst_base);

    // Also verify default 48-bit host-VA ceiling passes malformed >=48-bit packet high word.
    AssembleOptions host_opts{};
    host_opts.require_hook_records = true;
    host_opts.reject_unmet_waits = true;
    const u64 non_canon_addr = 0x6875000400001000ull;
    std::vector<u32> dcb48;
    std::vector<DcbNonDrawRecord> hooks48{{
        .dcb_off = 0u,
        .kind = NonDrawKind::WaitRegMem,
        .pkt_dwords = 7u,
        .flags = RecFlags::PackWait(2u, true),
        .a0 = non_canon_addr,
        .a1 = u64(1u) | (u64(0xFFFFFFFFu) << 32),
        .a2 = 10u,
        .hook_id = 1u,
    }};
    EmitPkt(dcb48, Op::WaitRegMem,
            {0x12u, u32(non_canon_addr), u32(non_canon_addr >> 32), 1u, 0xFFFFFFFFu, 10u});
    AssembledSubmissionPlan plan48{};
    AssembleSubmissionPlan(0x3000, dcb48, {}, {}, hooks48, ce, host_opts, plan48);
    assert(plan48.Covered());
}

void TestPostSpanRegSegmentExactDcbOff() {
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.reject_unmet_waits = false;

    std::vector<u32> dcb;
    // Span 0 at [0 .. 4): NOP-only padding inside span -> 0 post-span register deltas emitted at sp_end=4!
    EmitPkt(dcb, Op::Nop, {0u, 0u, 0u});
    const u32 sp0_end = static_cast<u32>(dcb.size());
    assert(sp0_end == 4u);

    // Non-draw EventWriteEop barrier at [4 .. 10), then a legitimate SetContextReg at [10 .. 13).
    EmitPkt(dcb, Op::EventWriteEop, {0x504u, 0x100000u, (1u << 29), 7u, 0u});
    EmitPkt(dcb, Op::SetContextReg, {0x0200u, 0xCAFEBABEu});
    const u32 final_off = static_cast<u32>(dcb.size());

    const std::vector<ZeroCpSpanSlice> spans{{
        .dcb_off = 0u,
        .dwords = sp0_end,
        .draws = 0u,
        .flags = 0u,
    }};

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(0x5000, dcb, {}, spans, {}, ce, opts, plan);
    assert(plan.Covered());

    // Confirm NO ApplyRegSegment exists at sp0_end == 4, while the later ApplyRegSegment has dcb_off == final_off (> sp0_end).
    bool saw_span = false;
    bool saw_reg_at_sp0_end = false;
    bool saw_later_reg = false;
    for (const PlanOp& op : plan.ops) {
        if (op.kind == PlanOpKind::ExecuteSpan && op.dcb_off == 0u) {
            saw_span = true;
        } else if (op.kind == PlanOpKind::ApplyRegSegment) {
            if (op.dcb_off == sp0_end) {
                saw_reg_at_sp0_end = true;
            } else if (op.dcb_off == final_off) {
                saw_later_reg = true;
            }
        }
    }
    assert(saw_span);
    assert(!saw_reg_at_sp0_end);
    assert(saw_later_reg);
}

void TestStage2ReleaseMemFenceAndCcbRecordsVerify() {
    ZeroCpCeState ce{};
    alignas(8) u64 fence_slot = 0;
    const u64 fence_va = reinterpret_cast<u64>(&fence_slot);
    const u64 dump_va = 0x0000000811220000ull;

    std::vector<u32> ccb;
    std::vector<CcbHookRecord> ccb_hooks;

    ccb_hooks.push_back(CcbHookRecord{
        .ccb_off = static_cast<u32>(ccb.size()),
        .kind = CcbOpKind::WriteConstRam,
        .pkt_dwords = 4u,
        .flags = 1u, // allocateCpRamWrite inline fill
        .a1 = 0x20u,
        .a2 = 2u,
        .hook_id = 0x11FD3E0u,
    });
    EmitPkt(ccb, Op::WriteConstRam, {0x20u, 0xAAAA1111u, 0xBBBB2222u});

    ccb_hooks.push_back(CcbHookRecord{
        .ccb_off = static_cast<u32>(ccb.size()),
        .kind = CcbOpKind::DumpConstRam,
        .pkt_dwords = 5u,
        .a0 = dump_va,
        .a1 = 0x20u,
        .a2 = 2u,
        .hook_id = 0x11FD280u,
    });
    EmitPkt(ccb, Op::DumpConstRam, {0x20u, 2u, u32(dump_va), u32(dump_va >> 32)});

    ccb_hooks.push_back(CcbHookRecord{
        .ccb_off = static_cast<u32>(ccb.size()),
        .kind = CcbOpKind::IncrementCeCounter,
        .pkt_dwords = 2u,
        .a2 = 1u,
        .hook_id = 0x11FD190u,
    });
    EmitPkt(ccb, Op::IncrementCeCounter, {1u});

    std::vector<u32> dcb;
    std::vector<DcbNonDrawRecord> dcb_hooks;

    dcb_hooks.push_back(DcbNonDrawRecord{
        .dcb_off = static_cast<u32>(dcb.size()),
        .kind = NonDrawKind::WaitOnCe,
        .pkt_dwords = 2u,
        .hook_id = 0x10781D0u,
    });
    EmitPkt(dcb, Op::WaitOnCeCounter, {1u});

    // Intra-submission ReleaseMem Data64 writing `0x00000001778899AA` followed by WaitRegMem on it:
    dcb_hooks.push_back(DcbNonDrawRecord{
        .dcb_off = static_cast<u32>(dcb.size()),
        .kind = NonDrawKind::ReleaseMem,
        .pkt_dwords = 7u,
        .flags = RecFlags::PackEop(2u, 0u),
        .a0 = fence_va,
        .a1 = 0x00000001778899AAull,
        .a2 = 0x14u,
        .hook_id = 0x108B0F0u,
    });
    EmitPkt(dcb, Op::ReleaseMem,
            {0x14u, (2u << 29), u32(fence_va), u32(fence_va >> 32), 0x778899AAu, 1u});

    dcb_hooks.push_back(DcbNonDrawRecord{
        .dcb_off = static_cast<u32>(dcb.size()),
        .kind = NonDrawKind::WaitRegMem,
        .pkt_dwords = 7u,
        .flags = RecFlags::PackWait(2u, true),
        .a0 = fence_va,
        .a1 = u64(0x778899AAu) | (u64(0xFFFFFFFFu) << 32),
        .a2 = 10u,
        .hook_id = 0x108B430u,
    });
    EmitPkt(dcb, Op::WaitRegMem,
            {0x12u, u32(fence_va), u32(fence_va >> 32), 0x778899AAu, 0xFFFFFFFFu, 10u});

    AssembleOptions opts{};
    opts.require_hook_records = true;
    opts.reject_unmet_waits = true;
    opts.require_ccb_records = true;
    opts.ccb_records = ccb_hooks;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(0x6000, dcb, ccb, {}, dcb_hooks, ce, opts, plan);
    assert(plan.Covered());
    assert(plan.ccb_dumps == 1u && plan.ccb_staging_bytes.size() == 8u);
    bool saw_release_mem = false;
    for (const PlanOp& op : plan.ops) {
        if (op.kind == PlanOpKind::ReleaseMem) {
            saw_release_mem = true;
            assert(op.a0 == fence_va && op.a1 == 0x00000001778899AAull);
        }
    }
    assert(saw_release_mem);

    // Negative check: drop one CCB hook record while require_ccb_records=true -> CcbUnsupported.
    ccb_hooks.pop_back();
    opts.ccb_records = ccb_hooks;
    AssembledSubmissionPlan bad_plan{};
    AssembleSubmissionPlan(0x6000, dcb, ccb, {}, dcb_hooks, ce, opts, bad_plan);
    assert(!bad_plan.Covered() && bad_plan.uncovered == UncoveredReason::CcbUnsupported);
}


namespace {

struct LowVaPage {
    void* ptr = nullptr;
    std::size_t size = 4096;

    LowVaPage() {
#ifdef _WIN32
        for (u64 cand = 0x30000000ull; cand < 0x70000000ull; cand += 0x01000000ull) {
            void* p = ::VirtualAlloc(reinterpret_cast<void*>(cand), size,
                                     MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (p != nullptr) {
                if ((reinterpret_cast<u64>(p) >> 40) == 0u) {
                    ptr = p;
                    std::memset(ptr, 0, size);
                    return;
                }
                ::VirtualFree(p, 0, MEM_RELEASE);
            }
        }
#else
        for (u64 cand = 0x30000000ull; cand < 0x70000000ull; cand += 0x01000000ull) {
            void* p = ::mmap(reinterpret_cast<void*>(cand), size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
            if (p != MAP_FAILED) {
                if ((reinterpret_cast<u64>(p) >> 40) == 0u) {
                    ptr = p;
                    std::memset(ptr, 0, size);
                    return;
                }
                ::munmap(p, size);
            }
        }
#endif
    }

    ~LowVaPage() {
#ifdef _WIN32
        if (ptr != nullptr) {
            ::VirtualFree(ptr, 0, MEM_RELEASE);
        }
#else
        if (ptr != nullptr) {
            ::munmap(ptr, size);
        }
#endif
    }
};

void EmitPredicatedPkt(std::vector<u32>& out, Op op, std::initializer_list<u32> body) {
    const u32 count_minus_1 = body.size() == 0 ? 0u : static_cast<u32>(body.size() - 1);
    out.push_back((3u << 30) | (count_minus_1 << 16) | (static_cast<u32>(op) << 8) | 1u);
    for (u32 w : body) {
        out.push_back(w);
    }
}

} // namespace

void TestStage3MultiLevelIndirectBufferCallAndChain() {
    ZeroCpCeState ce{};
    for (u32 k = 0; k < 16; ++k) {
        ce.constant_ram[k] = static_cast<u8>(0x30u + k);
    }
    ce.ce_dst_base = 0x500000ull;

    // Build 4 nested IB levels + 1 chained IB at depth 4:
    // top (depth 0) -> ib1 (depth 1) -> ib2 (depth 2, has span draw) -> ib3 (depth 3) ->
    // ib4a (depth 4) --chain--> ib4b (depth 4, returns to ib3 -> ib2 -> ib1 -> top).
    std::vector<u32> ib4b;
    EmitPkt(ib4b, Op::SetContextReg, {0x0110u, 0x4B4B4B4Bu});
    EmitPkt(ib4b, Op::EventWrite, {Event::SoVgtStreamoutFlush});

    std::vector<u32> ib4a;
    EmitPkt(ib4a, Op::SetContextReg, {0x010Fu, 0x4A4A4A4Au});
    const u64 ib4b_va = reinterpret_cast<u64>(ib4b.data());
    EmitPkt(ib4a, Op::IndirectBuffer,
            {u32(ib4b_va), u32(ib4b_va >> 32), u32(ib4b.size()) | (1u << 20)});
    // Trailing word after chained IB must NEVER execute!
    EmitPkt(ib4a, Op::SetContextReg, {0x010Fu, 0xBAD04A4Au});

    std::vector<u32> ib3;
    EmitPkt(ib3, Op::IndexBase, {0xABCD1000u, 0x33u});
    const u64 ib4a_va = reinterpret_cast<u64>(ib4a.data());
    EmitPkt(ib3, Op::IndirectBuffer, {u32(ib4a_va), u32(ib4a_va >> 32), u32(ib4a.size())});
    EmitPkt(ib3, Op::SetShReg, {0x0204u, 0x33330001u}); // compute SH word 4

    std::vector<u32> ib2;
    const u32 ib2_span_off = static_cast<u32>(ib2.size());
    EmitPkt(ib2, Op::SetContextReg, {0x0102u, 7u});
    EmitPkt(ib2, Op::DrawIndexAuto, {36u, 0x2u});
    const u32 ib2_span_dwords = static_cast<u32>(ib2.size()) - ib2_span_off;
    const u64 ib3_va = reinterpret_cast<u64>(ib3.data());
    EmitPkt(ib2, Op::IndirectBuffer, {u32(ib3_va), u32(ib3_va >> 32), u32(ib3.size())});

    std::vector<u32> ib1;
    // Note: entering non-chained `ib1` resets `cblock` (`ce_count = de_count = 0`), so this CCB
    // handshake inside `ib1` exercises exact counter reset parity with `cp_graphics.cpp:1035`!
    EmitPkt(ib1, Op::WaitOnCeCounter, {1u});
    EmitPkt(ib1, Op::IncrementDeCounter, {0u});
    const u64 ib2_va = reinterpret_cast<u64>(ib2.data());
    EmitPkt(ib1, Op::IndirectBuffer, {u32(ib2_va), u32(ib2_va >> 32), u32(ib2.size())});
    EmitPkt(ib1, Op::SetContextReg, {0x0111u, 0x11112222u});

    std::vector<u32> top_dcb;
    EmitPkt(top_dcb, Op::SetContextReg, {0x0100u, 0x0000AAAAu});
    const u64 ib1_va = reinterpret_cast<u64>(ib1.data());
    EmitPkt(top_dcb, Op::IndirectBuffer, {u32(ib1_va), u32(ib1_va >> 32), u32(ib1.size())});
    EmitPkt(top_dcb, Op::SetContextReg, {0x0112u, 0x99998888u});

    std::vector<u32> ccb;
    EmitPkt(ccb, Op::DumpConstRamOffset, {0u, 4u, 0x40u});
    EmitPkt(ccb, Op::IncrementCeCounter, {0u});

    const std::array<ZeroCpSpanSlice, 1> ib2_spans{{
        {.dcb_off = ib2_span_off, .dwords = ib2_span_dwords, .draws = 1u, .flags = 0u},
    }};
    const std::array<ZeroCpIbSpanSet, 1> ib_sets{{
        {.ib_guest_addr = ib2_va, .spans = ib2_spans},
    }};

    AssembleOptions opts{};
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.initial_vgt_dma_base_hi = 0xAA000000u;
    opts.initial_cp_strmout_cntl = 0x00000020u;
    opts.ib_span_sets = ib_sets;

    AssembledSubmissionPlan plan{};
    const u64 top_va = reinterpret_cast<u64>(top_dcb.data());
    AssembleSubmissionPlan(top_va, top_dcb, ccb, {}, {}, ce, opts, plan);
    assert(plan.Covered());
    assert(plan.ib_calls == 4u);
    assert(plan.ib_chains == 1u);
    assert(plan.total_draws == 1u && plan.span_draws == 1u);
    assert(!plan.ib_words.empty());
    assert(plan.walk_slices.size() >= 6u);
    assert(plan.final_vgt_dma_base_hi == 0xAA000033u);
    assert(plan.final_cp_strmout_cntl == 0x00000021u);

    // Overwrite guest IB memory after assembly to prove `plan.ib_words` is a self-contained snapshot!
    const std::vector<u32> ib1_saved = ib1;
    const std::vector<u32> ib4b_saved = ib4b;
    std::fill(ib1.begin(), ib1.end(), 0xDEADDEADu);
    std::fill(ib4a.begin(), ib4a.end(), 0xDEADDEADu);
    std::fill(ib4b.begin(), ib4b.end(), 0xDEADDEADu);

    std::vector<u32> regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    std::array<u32, AssembledSubmissionPlan::kComputeWords> cs{};
    ZeroCpCeState out_ce = ce;
    ReplayPlanState(plan, regs.data(), regs.size(), cs.data(), cs.size(), nullptr, nullptr,
                    nullptr, &out_ce);
    assert(regs[Bank::Context + 0x0100u] == 0x0000AAAAu);
    assert(regs[Bank::Context + 0x0102u] == 7u);
    assert(regs[Reg::VgtNumIndices] == 36u);
    assert(regs[Reg::VgtDmaBase] == 0xABCD1000u);
    assert(regs[Reg::VgtDmaBaseHi] == 0xAA000033u);
    assert(regs[Bank::Context + 0x010Fu] == 0x4A4A4A4Au); // NOT overwritten by post-chain packet!
    assert(regs[Bank::Context + 0x0110u] == 0x4B4B4B4Bu);
    assert(regs[Bank::Context + 0x0111u] == 0x11112222u);
    assert(regs[Bank::Context + 0x0112u] == 0x99998888u);
    assert(regs[Reg::CpStrmoutCntl] == 0x00000021u);
    assert(cs[4] == 0x33330001u);

    // Verify AdvanceRmwShadowFromDcb across nested IBs as well (restore ib1..ib4 first).
    ib1 = ib1_saved;
    ib4b = ib4b_saved;
    EmitPkt(ib4b, Op::SetPredication, {0u, (1u << 16)}); // active predication inside IB
    const u64 new_ib4b_va = reinterpret_cast<u64>(ib4b.data());
    ib4a.clear();
    EmitPkt(ib4a, Op::SetContextReg, {0x010Fu, 0x4A4A4A4Au});
    EmitPkt(ib4a, Op::IndirectBuffer,
            {u32(new_ib4b_va), u32(new_ib4b_va >> 32), u32(ib4b.size()) | (1u << 20)});
    const u64 new_ib4a_va = reinterpret_cast<u64>(ib4a.data());
    ib3.clear();
    EmitPkt(ib3, Op::IndexBase, {0xABCD1000u, 0x33u});
    EmitPkt(ib3, Op::IndirectBuffer, {u32(new_ib4a_va), u32(new_ib4a_va >> 32), u32(ib4a.size())});
    EmitPkt(ib3, Op::SetShReg, {0x0204u, 0x33330001u});
    const u64 new_ib3_va = reinterpret_cast<u64>(ib3.data());
    ib2.clear();
    EmitPkt(ib2, Op::SetContextReg, {0x0102u, 7u});
    EmitPkt(ib2, Op::DrawIndexAuto, {36u, 0x2u});
    EmitPkt(ib2, Op::IndirectBuffer, {u32(new_ib3_va), u32(new_ib3_va >> 32), u32(ib3.size())});
    const u64 new_ib2_va = reinterpret_cast<u64>(ib2.data());
    ib1.clear();
    EmitPkt(ib1, Op::WaitOnCeCounter, {1u});
    EmitPkt(ib1, Op::IncrementDeCounter, {0u});
    EmitPkt(ib1, Op::IndirectBuffer, {u32(new_ib2_va), u32(new_ib2_va >> 32), u32(ib2.size())});
    EmitPkt(ib1, Op::SetContextReg, {0x0111u, 0x11112222u});
    const u64 new_ib1_va = reinterpret_cast<u64>(ib1.data());
    top_dcb.clear();
    EmitPkt(top_dcb, Op::SetContextReg, {0x0100u, 0x0000AAAAu});
    EmitPkt(top_dcb, Op::IndirectBuffer, {u32(new_ib1_va), u32(new_ib1_va >> 32), u32(ib1.size())});
    EmitPkt(top_dcb, Op::SetContextReg, {0x0112u, 0x99998888u});
    u32 rmw_hi = 0xAA000000u;
    u32 rmw_so = 0x00000020u;
    bool rmw_pred = false;
    AdvanceRmwShadowFromDcb(rmw_hi, rmw_so, rmw_pred, top_dcb, 48u, 0x1000ull);
    assert(rmw_hi == 0xAA000033u && rmw_so == 0x00000021u && rmw_pred);

    // Negative check: 5 nested non-chained IB calls (> kMaxIbDepth = 4) must reject cleanly!
    std::vector<u32> ib5{2u << 30};
    const u64 ib5_va = reinterpret_cast<u64>(ib5.data());
    ib4a.clear();
    EmitPkt(ib4a, Op::IndirectBuffer, {u32(ib5_va), u32(ib5_va >> 32), u32(ib5.size())});
    ib3.clear();
    EmitPkt(ib3, Op::IndirectBuffer, {u32(ib4a_va), u32(ib4a_va >> 32), u32(ib4a.size())});
    ib2.clear();
    EmitPkt(ib2, Op::IndirectBuffer, {u32(ib3_va), u32(ib3_va >> 32), u32(ib3.size())});
    ib1.clear();
    EmitPkt(ib1, Op::IndirectBuffer, {u32(ib2_va), u32(ib2_va >> 32), u32(ib2.size())});
    top_dcb.clear();
    EmitPkt(top_dcb, Op::IndirectBuffer, {u32(ib1_va), u32(ib1_va >> 32), u32(ib1.size())});
    AssembledSubmissionPlan deep_plan{};
    AssembleSubmissionPlan(top_va, top_dcb, {}, {}, {}, ce, opts, deep_plan);
    assert(!deep_plan.Covered() && deep_plan.uncovered == UncoveredReason::IndirectBuffer);
}

void TestStage3CondExecSkipTakenAndHazards() {
    ZeroCpCeState ce{};
    // Place `0` at CE RAM offset 0 so a `DumpConstRam` can clear a live non-zero flag!
    ce.constant_ram.fill(0u);

    alignas(16) std::array<u32, 8> cond_words{0u, 1u, 99u, 0u, 0u, 0u, 0u, 0u};
    const u64 cond0_va = reinterpret_cast<u64>(&cond_words[0]); // 0 -> skip
    const u64 cond1_va = reinterpret_cast<u64>(&cond_words[1]); // 1 -> execute
    const u64 cond2_va = reinterpret_cast<u64>(&cond_words[2]); // 99 in RAM, overwritten with 0 by CcbDump!
    const u64 cond3_va = reinterpret_cast<u64>(&cond_words[3]); // 0 in RAM, overwritten with 7 by WriteData!

    std::vector<u32> ccb;
    EmitPkt(ccb, Op::DumpConstRam, {0u, 1u, u32(cond2_va), u32(cond2_va >> 32)});

    std::vector<u32> dcb;
    // 1) 4-dword CIK `CondExec` on `cond0_va == 0`: skip 9 dwords (SetContextReg[3] + uncovered DrawIndex2[6]).
    EmitPkt(dcb, Op::CondExec, {u32(cond0_va), u32(cond0_va >> 32), 0u, 9u});
    const u32 skip1_start = static_cast<u32>(dcb.size());
    EmitPkt(dcb, Op::SetContextReg, {0x0200u, 0xDEAD0001u});
    EmitPkt(dcb, Op::DrawIndex2, {10u, 0x1000u, 0u, 3u, 0u});
    assert(static_cast<u32>(dcb.size()) - skip1_start == 9u);

    // 2) 3-dword GFX6 `CondExec` on `cond1_va == 1`: taken! Executes SetContextReg(0x0201 = 0x12345678).
    EmitPkt(dcb, Op::CondExec, {u32(cond1_va), u32(cond1_va >> 32), 3u});
    EmitPkt(dcb, Op::SetContextReg, {0x0201u, 0x12345678u});

    // 3) 4-dword CIK `CondExec` on `cond2_va` (cleared to 0 by leading `DumpConstRam`): skip 3 dwords!
    EmitPkt(dcb, Op::CondExec, {u32(cond2_va), u32(cond2_va >> 32), 0u, 3u});
    EmitPkt(dcb, Op::SetContextReg, {0x0202u, 0xDEAD0002u});

    // 4) Intra-submission `WriteData` writes `7` to `cond3_va`, then `CondExec` takes the branch!
    EmitPkt(dcb, Op::WriteData, {(5u << 8), u32(cond3_va), u32(cond3_va >> 32), 7u});
    EmitPkt(dcb, Op::CondExec, {u32(cond3_va), u32(cond3_va >> 32), 0u, 3u});
    EmitPkt(dcb, Op::SetContextReg, {0x0203u, 0xCAFE7777u});

    AssembleOptions opts{};
    opts.allow_cond_exec = true;
    opts.min_mapped_guest_va = 0x1000ull;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, ccb, {}, {}, ce, opts, plan);
    assert(plan.Covered());
    assert(plan.cond_exec_evaluated == 4u);
    assert(plan.cond_exec_skipped == 2u);
    assert(plan.total_draws == 0u); // Skipped DrawIndex2 was never executed!

    std::vector<u32> regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    ReplayPlanState(plan, regs.data(), regs.size(), nullptr, 0, nullptr, nullptr, nullptr, nullptr);
    assert(regs[Bank::Context + 0x0200u] == 0u);
    assert(regs[Bank::Context + 0x0201u] == 0x12345678u);
    assert(regs[Bank::Context + 0x0202u] == 0u);
    assert(regs[Bank::Context + 0x0203u] == 0xCAFE7777u);

    // Negative check A: `CondExec` skip landing inside a packet body (non-Type2/3 header) -> InvalidPm4!
    std::vector<u32> bad_target_dcb;
    EmitPkt(bad_target_dcb, Op::CondExec, {u32(cond0_va), u32(cond0_va >> 32), 0u, 2u});
    EmitPkt(bad_target_dcb, Op::SetContextReg, {0x0200u, 0x00112233u, 0x00445566u}); // body[1] has top bits 00
    AssembledSubmissionPlan bad_target_plan{};
    AssembleSubmissionPlan(0x8000, bad_target_dcb, {}, {}, {}, ce, opts, bad_target_plan);
    assert(!bad_target_plan.Covered() && bad_target_plan.uncovered == UncoveredReason::InvalidPm4);

    // Negative check B: GPU `DmaData` overwriting `cond1_va` before `CondExec` -> CondExec fallback!
    std::vector<u32> hazard_dcb;
    const u64 dma_src = reinterpret_cast<u64>(&cond_words[4]);
    EmitPkt(hazard_dcb, Op::DmaData,
            {0u, u32(dma_src), u32(dma_src >> 32), u32(cond1_va), u32(cond1_va >> 32), 4u});
    EmitPkt(hazard_dcb, Op::CondExec, {u32(cond1_va), u32(cond1_va >> 32), 0u, 3u});
    EmitPkt(hazard_dcb, Op::SetContextReg, {0x0200u, 1u});
    AssembledSubmissionPlan hazard_plan{};
    AssembleSubmissionPlan(0x9000, hazard_dcb, {}, {}, {}, ce, opts, hazard_plan);
    assert(!hazard_plan.Covered() && hazard_plan.uncovered == UncoveredReason::CondExec);
}

void TestStage3SetPredicationModesAndConservation() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr && "40-bit anonymous page must map on x86_64 Linux");
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);

    // Layout inside 40-bit page:
    // +0x000: ZPass counter buffer A (8 pairs = 128 B): valid, 0 samples -> KnownSkip (DrawIfTrue=1)
    // +0x100: ZPass counter buffer B (8 pairs = 128 B): valid, 42 samples -> KnownDraw (DrawIfTrue=1)
    // +0x200: ZPass counter buffer C (8 pairs = 128 B): unready (Valid bit = 0)
    // +0x300: Bool32 = 0
    // +0x310: Bool64 = 0x0000000200000000ull (high 32 bits non-zero!)
    constexpr u64 kValid = 0x8000000000000000ull;
    auto* zpass_zero = reinterpret_cast<u64*>(base_u8 + 0x000);
    auto* zpass_vis = reinterpret_cast<u64*>(base_u8 + 0x100);
    for (u32 p = 0; p < 8u; ++p) {
        zpass_zero[p * 2 + 0] = kValid | 100ull;
        zpass_zero[p * 2 + 1] = kValid | 100ull; // 0 passed samples
        zpass_vis[p * 2 + 0] = kValid | 200ull;
        zpass_vis[p * 2 + 1] = kValid | (p == 3u ? 242ull : 200ull); // 42 passed samples
    }
    const u64 zpass_zero_va = base_va + 0x000;
    const u64 zpass_vis_va = base_va + 0x100;
    const u64 zpass_unready_va = base_va + 0x200;
    const u64 bool32_va = base_va + 0x300;
    const u64 bool64_va = base_va + 0x310;
    *reinterpret_cast<u32*>(bool32_va) = 0u;
    *reinterpret_cast<u64*>(bool64_va) = 0x0000000200000000ull;

    std::vector<u32> dcb;
    std::vector<ZeroCpSpanSlice> spans;

    // 1) Activate ZPass predication on `zpass_zero_va` (`DrawIfTrue = 1` -> `KnownSkip` for predicated ops).
    EmitPkt(dcb, Op::SetPredication,
            {u32(zpass_zero_va), u32((zpass_zero_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});

    // 2) Non-predicated span (`header & 1 == 0`) while predication is active MUST still execute!
    const u32 sp0_off = static_cast<u32>(dcb.size());
    EmitPkt(dcb, Op::SetContextReg, {0x0300u, 0x1111u});
    EmitPkt(dcb, Op::DrawIndexAuto, {12u, 0x2u});
    spans.push_back({.dcb_off = sp0_off,
                     .dwords = static_cast<u32>(dcb.size()) - sp0_off,
                     .draws = 1u,
                     .flags = 0u});

    // 3) Predicated `DrawIndex2` outside span (`KnownSkip`): skipped, YET updates `Vgt*` regs!
    EmitPredicatedPkt(dcb, Op::DrawIndex2, {64u, 0x77770000u, 0x05u, 30u, 0x2u});

    // 4) Predicated `DispatchDirect` (`KnownSkip`): skipped BEFORE touching `cs_state`!
    EmitPredicatedPkt(dcb, Op::DispatchDirect, {8u, 8u, 1u, 1u});

    // 5) Activate ZPass predication on `zpass_vis_va` (`KnownDraw`): predicated draw outside span
    //    emits `InlinePredicatedDraw`!
    EmitPkt(dcb, Op::SetPredication,
            {u32(zpass_vis_va), u32((zpass_vis_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});
    EmitPredicatedPkt(dcb, Op::DrawIndexAuto, {18u, 0x2u});

    // 6) Unready ZPass with `HintNoWait = 1` (`bit 12`): hardware draws immediately (`KnownDraw`)!
    EmitPkt(dcb, Op::SetPredication,
            {u32(zpass_unready_va),
             u32((zpass_unready_va >> 32) & 0xFFu) | (1u << 8) | (1u << 12) | (1u << 16)});
    EmitPredicatedPkt(dcb, Op::DispatchDirect, {4u, 2u, 1u, 1u});

    // 7) `Bool32(0)` + `Continue` `Bool64(non-zero)` with `DrawIfTrue = 0` (inverted):
    //    Stream-ordered `WriteData` after step 6's `DispatchDirect` proves these values are newer
    //    than the compute dispatch under default `strict_compute_cond_sync = true`!
    EmitPkt(dcb, Op::WriteData, {(2u << 8), u32(bool32_va), u32(bool32_va >> 32), 0u});
    EmitPkt(dcb, Op::WriteData,
            {(2u << 8), u32(bool64_va), u32(bool64_va >> 32), 0u, 2u});
    EmitPkt(dcb, Op::SetPredication,
            {u32(bool32_va), u32((bool32_va >> 32) & 0xFFu) | (1u << 8) | (4u << 16)});
    EmitPkt(dcb, Op::SetPredication,
            {u32(bool64_va), u32((bool64_va >> 32) & 0xFFu) | (0u << 8) | (3u << 16) | (1u << 31)});
    EmitPredicatedPkt(dcb, Op::DispatchDirect, {99u, 99u, 99u, 1u});

    // 8) Clear predication at end of submission.
    EmitPkt(dcb, Op::SetPredication, {0u, 0u});

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_predication = true;
    opts.max_guest_va_bits = 40;
    opts.num_counter_pairs = 8u;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.initial_vgt_dma_base_hi = 0xCC000000u;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(0x100000ull, dcb, {}, spans, {}, ce, opts, plan);
    assert(plan.Covered());
    assert(!plan.final_predication_active);
    assert(plan.span_draws == 1u);
    assert(plan.predicated_skipped == 3u); // 1 DrawIndex2 + 2 DispatchDirects skipped!

    u32 inline_pred_draws = 0;
    u32 set_pred_ops = 0;
    for (const PlanOp& op : plan.ops) {
        if (op.kind == PlanOpKind::InlinePredicatedDraw) {
            ++inline_pred_draws;
        } else if (op.kind == PlanOpKind::SetPredication) {
            ++set_pred_ops;
        }
    }
    assert(inline_pred_draws == 1u);
    assert(set_pred_ops == 6u);

    std::vector<u32> regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    std::array<u32, AssembledSubmissionPlan::kComputeWords> cs{};
    ReplayPlanState(plan, regs.data(), regs.size(), cs.data(), cs.size(), nullptr, nullptr,
                    nullptr, nullptr);
    // Skipped DrawIndex2 still updated VgtDmaBase/VgtDmaBaseHi, then InlinePredicatedDraw updated VgtNumIndices=18!
    assert(regs[Reg::VgtDmaMaxSize] == 64u);
    assert(regs[Reg::VgtDmaBase] == 0x77770000u);
    assert(regs[Reg::VgtDmaBaseHi] == 0xCC000005u);
    assert(regs[Reg::VgtNumIndices] == 18u);
    // Only step 6's DispatchDirect(4, 2, 1, 1) ran; steps 4 and 7 were skipped!
    assert(cs[1] == 4u && cs[2] == 2u && cs[3] == 1u && cs[0] == 1u);

    // Negative check A: Unready ZPass with `HintNoWait = 0` must yield `PredicationActive`!
    std::vector<u32> unready_dcb;
    EmitPkt(unready_dcb, Op::SetPredication,
            {u32(zpass_unready_va), u32((zpass_unready_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});
    EmitPredicatedPkt(unready_dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    AssembledSubmissionPlan unready_plan{};
    AssembleSubmissionPlan(0x100000ull, unready_dcb, {}, {}, {}, ce, opts, unready_plan);
    assert(!unready_plan.Covered() && unready_plan.uncovered == UncoveredReason::PredicationActive);

    // Negative check B: In-submission `EventWrite(ZPassDone)` writing `zpass_vis_va` before
    // `SetPredication` on `zpass_vis_va` must yield `PredicationActive` (live GPU occlusion hazard)!
    std::vector<u32> occ_hazard_dcb;
    EmitPkt(occ_hazard_dcb, Op::EventWrite,
            {21u | (1u << 8) /* ZpassDone | IndexZpassDone */, u32(zpass_vis_va),
             u32(zpass_vis_va >> 32)});
    EmitPkt(occ_hazard_dcb, Op::SetPredication,
            {u32(zpass_vis_va), u32((zpass_vis_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});
    EmitPredicatedPkt(occ_hazard_dcb, Op::DrawIndexAuto, {3u, 0x2u});
    AssembledSubmissionPlan occ_plan{};
    AssembleSubmissionPlan(0x100000ull, occ_hazard_dcb, {}, {}, {}, ce, opts, occ_plan);
    assert(!occ_plan.Covered() && occ_plan.uncovered == UncoveredReason::PredicationActive);
}


void TestStage4InterSubmissionInFlightTrackerAndHazards() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* page = static_cast<u8*>(low_page.ptr);
    const u64 page_va = reinterpret_cast<u64>(page);

    // Guest memory layout (all initially ZERO in RAM — GPU hasn't executed Sub 1 yet!):
    // +0x000: 64-bit EOP fence (`fence_va`)
    // +0x010: 16-byte WriteData block (`cond_va` at +0x018, >8B staged write!)
    // +0x100: 128-byte ZPass counter block (`zpass_va`, staged from CcbDump!)
    // +0x200: 32-bit EOS fence (`eos_va`)
    // +0x210: 64-bit ASC compute ReleaseMem flag (`asc_va`)
    const u64 fence_va = page_va + 0x000;
    const u64 write16_va = page_va + 0x010;
    const u64 cond_va = page_va + 0x018;
    const u64 zpass_va = page_va + 0x100;
    const u64 eos_va = page_va + 0x200;
    const u64 asc_va = page_va + 0x210;

    ZeroCpCeState ce{};
    constexpr u64 kValid = 0x8000000000000000ull;
    for (u32 p = 0; p < 8u; ++p) {
        const u64 b_val = kValid | 500ull;
        const u64 e_val = kValid | (p == 0u ? 599ull : 500ull); // 99 passed samples
        std::memcpy(ce.constant_ram.data() + p * 16u, &b_val, 8u);
        std::memcpy(ce.constant_ram.data() + p * 16u + 8u, &e_val, 8u);
    }

    ZeroCpInFlightTracker tracker;

    AssembleOptions opts{};
    opts.reject_unmet_waits = true;
    opts.allow_cond_exec = true;
    opts.allow_predication = true;
    opts.allow_indirect_draws = true;
    opts.max_guest_va_bits = 40;
    opts.num_counter_pairs = 8u;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.in_flight_tracker = &tracker;

    // --- Submission 1 (stamp = 1, covered GFX): writes EOP(64-bit), WriteData(16B), CcbDump(128B) ---
    std::vector<u32> sub1_ccb;
    EmitPkt(sub1_ccb, Op::DumpConstRam, {0u, 32u /* 128 B */, u32(zpass_va), u32(zpass_va >> 32)});

    std::vector<u32> sub1_dcb;
    EmitPkt(sub1_dcb, Op::EventWriteEop,
            {0x504u, u32(fence_va), u32((fence_va >> 32) & 0xFFFFu) | (2u << 29), 0xABCD1234u, 7u});
    EmitPkt(sub1_dcb, Op::WriteData,
            {(5u << 8), u32(write16_va), u32(write16_va >> 32), 0x11u, 0x22u, 0x00000001u, 0x44u});

    AssembledSubmissionPlan sub1_plan{};
    AssembleSubmissionPlan(page_va + 0x800, sub1_dcb, sub1_ccb, {}, {}, ce, opts, sub1_plan);
    assert(sub1_plan.Covered());
    assert(sub1_plan.exported_writes.size() == 3u);
    tracker.CommitPlanWrites(1ull, sub1_plan);
    assert(tracker.PendingCount() == 3u);
    // Confirm guest RAM is STILL zero while Sub 1 is in-flight!
    assert(*reinterpret_cast<const u64*>(fence_va) == 0ull);
    assert(*reinterpret_cast<const u32*>(cond_va) == 0u);

    // --- Submission 2 (stamp = 2, GFX): waits on Sub 1's EOP, branches on Sub 1's 16B WriteData,
    //     and predicates on Sub 1's 128B ZPass CcbDump! ---
    std::vector<u32> sub2_dcb;
    EmitPkt(sub2_dcb, Op::WaitRegMem,
            {0x12u, u32(fence_va), u32(fence_va >> 32), 0xABCD1234u, 0xFFFFFFFFu, 10u});
    EmitPkt(sub2_dcb, Op::WaitRegMem,
            {0x12u, u32(fence_va + 4u), u32((fence_va + 4u) >> 32), 7u, 0xFFFFFFFFu, 10u});
    EmitPkt(sub2_dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 3u});
    EmitPkt(sub2_dcb, Op::SetContextReg, {0x0250u, 0x77771111u});
    EmitPkt(sub2_dcb, Op::SetPredication,
            {u32(zpass_va), u32((zpass_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});
    EmitPredicatedPkt(sub2_dcb, Op::DrawIndexAuto, {6u, 0x2u});
    EmitPkt(sub2_dcb, Op::SetPredication, {0u, 0u});

    AssembledSubmissionPlan sub2_plan{};
    AssembleSubmissionPlan(page_va + 0x900, sub2_dcb, {}, {}, {}, ce, opts, sub2_plan);
    assert(sub2_plan.Covered());
    assert(sub2_plan.cond_exec_evaluated == 1u && sub2_plan.cond_exec_skipped == 0u);
    assert(sub2_plan.inline_predicated_draws == 1u);

    std::vector<u32> regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    ReplayPlanState(sub2_plan, regs.data(), regs.size(), nullptr, 0, nullptr, nullptr, nullptr,
                    nullptr);
    assert(regs[Bank::Context + 0x0250u] == 0x77771111u);

    // --- Submission 3 (stamp = 3, fallback GFX): writes EOS fence + DmaData over `cond_va` ---
    std::vector<u32> fb_dcb;
    EmitPkt(fb_dcb, Op::EventWriteEos,
            {0x52Fu, u32(eos_va), u32((eos_va >> 32) & 0xFFFFu) | (2u << 29), 0x55AAu});
    EmitPkt(fb_dcb, Op::DmaData,
            {0u, u32(page_va + 0x300), u32((page_va + 0x300) >> 32), u32(cond_va),
             u32(cond_va >> 32), 4u});
    u32 rmw_hi = 0u, rmw_so = 0u;
    bool rmw_pred = false;
    tracker.RecordFallbackGfxSubmission(3ull, fb_dcb, {}, ce, rmw_hi, rmw_so, rmw_pred, 8u, 40u,
                                        0x1000ull);

    // Sub 4a: `WaitRegMem` on fallback Sub 3's EOS fence succeeds!
    std::vector<u32> sub4a_dcb;
    EmitPkt(sub4a_dcb, Op::WaitRegMem,
            {0x12u, u32(eos_va), u32(eos_va >> 32), 0x55AAu, 0xFFFFFFFFu, 10u});
    AssembledSubmissionPlan sub4a_plan{};
    AssembleSubmissionPlan(page_va + 0xA00, sub4a_dcb, {}, {}, {}, ce, opts, sub4a_plan);
    assert(sub4a_plan.Covered());

    // Sub 4b: `CondExec` on `cond_va` (now tainted by Sub 3's `DmaData`) MUST reject as `CondExec`!
    std::vector<u32> sub4b_dcb;
    EmitPkt(sub4b_dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 3u});
    EmitPkt(sub4b_dcb, Op::SetContextReg, {0x0251u, 1u});
    AssembledSubmissionPlan sub4b_plan{};
    AssembleSubmissionPlan(page_va + 0xA40, sub4b_dcb, {}, {}, {}, ce, opts, sub4b_plan);
    assert(!sub4b_plan.Covered() && sub4b_plan.uncovered == UncoveredReason::CondExec);

    // --- Submission 5 (stamp = 5, Async Compute ACB): writes ReleaseMem Data64 to `asc_va` ---
    std::vector<u32> acb;
    EmitPkt(acb, Op::ReleaseMem,
            {0x14u, (2u << 29), u32(asc_va), u32(asc_va >> 32), 1u, 0u});
    tracker.RecordComputeSubmission(5ull, acb, 40u, 0x1000ull);

    // While ASC stamp 5 is unretired, GFX `WaitRegMem` on `asc_va` is covered when
    // BB_ZERO_CP_ALLOW_UNMET_WAIT=1 (RunZeroCpPlan waits via Status::Wait), and rejects as
    // UnmetWaitLabel when BB_ZERO_CP_ALLOW_UNMET_WAIT=0.
    std::vector<u32> asc_wait_dcb;
    EmitPkt(asc_wait_dcb, Op::WaitRegMem,
            {0x12u, u32(asc_va), u32(asc_va >> 32), 1u, 0xFFFFFFFFu, 10u});
    AssembledSubmissionPlan asc_wait_plan{};
    AssembleSubmissionPlan(page_va + 0xA80, asc_wait_dcb, {}, {}, {}, ce, opts, asc_wait_plan);
    assert(asc_wait_plan.Covered());
    SetAllowUnmetWaitForTest(false);
    AssembleSubmissionPlan(page_va + 0xA80, asc_wait_dcb, {}, {}, {}, ce, opts, asc_wait_plan);
    assert(!asc_wait_plan.Covered() && asc_wait_plan.uncovered == UncoveredReason::UnmetWaitLabel);
    SetAllowUnmetWaitForTest(true);

    // Simulate GPU retiring stamps 1..5: guest RAM receives `1` at `asc_va`, tracker prunes all!
    *reinterpret_cast<u64*>(asc_va) = 1ull;
    tracker.RetireUpTo(5ull);
    assert(tracker.PendingCount() == 0u && tracker.RetiredStamp() == 5ull);

    AssembleSubmissionPlan(page_va + 0xA80, asc_wait_dcb, {}, {}, {}, ce, opts, asc_wait_plan);
    assert(asc_wait_plan.Covered());

    // --- Bounded capacity overflow hazard check ---
    tracker.SetMaxEntries(16u);
    for (u64 s = 10ull; s < 30ull; ++s) {
        std::vector<u32> tiny_acb;
        const u64 slot_va = page_va + 0x400 + (s - 10ull) * 8ull;
        EmitPkt(tiny_acb, Op::ReleaseMem,
                {0x14u, (2u << 29), u32(slot_va), u32(slot_va >> 32), 1u, 0u});
        tracker.RecordComputeSubmission(s, tiny_acb, 40u, 0x1000ull);
    }
    assert(tracker.PendingCount() == 16u); // Stamps 10..13 were evicted into `overflow_until_stamp_=13`!
    std::vector<u32> ovf_dcb;
    EmitPkt(ovf_dcb, Op::CondExec, {u32(asc_va), u32(asc_va >> 32), 0u, 3u});
    EmitPkt(ovf_dcb, Op::SetContextReg, {0x0252u, 2u});
    AssembledSubmissionPlan ovf_plan{};
    AssembleSubmissionPlan(page_va + 0xAC0, ovf_dcb, {}, {}, {}, ce, opts, ovf_plan);
    assert(!ovf_plan.Covered() && ovf_plan.uncovered == UncoveredReason::CondExec);

    // Once GPU retires through stamp 13, overflow window clears and `asc_va` resolves again!
    tracker.RetireUpTo(13ull);
    AssembleSubmissionPlan(page_va + 0xAC0, ovf_dcb, {}, {}, {}, ce, opts, ovf_plan);
    assert(ovf_plan.Covered());
}

void TestStage4AllFiveDrawIndirectOpcodesAndStateConservation() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    const u64 page_va = reinterpret_cast<u64>(low_page.ptr);
    // ZPass counter at +0x000: valid with 0 samples -> KnownSkip!
    constexpr u64 kValid = 0x8000000000000000ull;
    auto* zpass_zero = reinterpret_cast<u64*>(low_page.ptr);
    for (u32 p = 0; p < 8u; ++p) {
        zpass_zero[p * 2 + 0] = kValid | 10ull;
        zpass_zero[p * 2 + 1] = kValid | 10ull;
    }

    const u64 args_base = 0x0000000810000000ull;
    const u64 count_buf = 0x0000000820000040ull;

    // Put `DrawIndexIndirectCountMulti` inside a nested `IndirectBuffer` to verify IB + DrawIndirect!
    std::vector<u32> ib;
    EmitPkt(ib, Op::SetContextReg, {0x0190u, 0xABCD009Du});
    EmitPkt(ib, Op::DrawIndexIndirectCountMulti,
            {0x400u, 4u, 5u, (1u << 30) /* CountInMemory */, 64u, u32(count_buf),
             u32(count_buf >> 32), 20u, 0x2u});

    std::vector<u32> dcb;
    EmitPkt(dcb, Op::SetContextReg, {0x0180u, 0x11223344u});
        EmitPkt(dcb, Op::SetBase,
            {1u /* DrawIndexIndirectPatchTable */, u32(args_base), u32(args_base >> 32)});

    // 1. DrawIndirect (0x24)
    EmitPkt(dcb, Op::DrawIndirect, {0x40u, 2u, 3u, 0x2u});
    // 2. DrawIndexIndirect (0x25)
    EmitPkt(dcb, Op::DrawIndexIndirect, {0x80u, 2u, 3u, 0x2u});
    // 3. DrawIndirectMulti (0x2C)
    EmitPkt(dcb, Op::DrawIndirectMulti, {0x100u, 2u, 3u, 8u, 16u, 0x2u});
    // 4. DrawIndexIndirectMulti (0x38)
    EmitPkt(dcb, Op::DrawIndexIndirectMulti, {0x200u, 2u, 3u, 12u, 20u, 0x2u});
    // 5. Nested IB with DrawIndexIndirectCountMulti (0x9D)
    const u64 ib_va = reinterpret_cast<u64>(ib.data());
    EmitPkt(dcb, Op::IndirectBuffer, {u32(ib_va), u32(ib_va >> 32), u32(ib.size())});
    // 6. Predicated DrawIndexIndirect under KnownSkip -> PredicatedDrawSkipped (aux1 == 0)!
    EmitPkt(dcb, Op::SetPredication,
            {u32(page_va), u32((page_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});
    EmitPredicatedPkt(dcb, Op::DrawIndexIndirect, {0x300u, 2u, 3u, 0x2u});
    EmitPkt(dcb, Op::SetPredication, {0u, 0u});

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_indirect_draws = true;
    opts.allow_indirect_buffers = true;
    opts.allow_predication = true;
    opts.max_guest_va_bits = 48;
    opts.min_mapped_guest_va = 0x1000ull;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, {}, {}, {}, ce, opts, plan);
    assert(plan.Covered());
    assert(plan.total_draws == 6u);
    assert(plan.indirect_draws == 5u);
    assert(plan.predicated_skipped == 1u);
    assert(plan.span_draws == 0u);

    std::vector<PlanOp> ind_ops;
    for (const PlanOp& op : plan.ops) {
        if (op.kind == PlanOpKind::DrawIndirect) {
            ind_ops.push_back(op);
        } else if (op.kind == PlanOpKind::PredicatedDrawSkipped) {
            assert(op.aux0 == 1u && op.aux1 == 0u); // Indirect draw never consumes draw_prep!
        }
    }
    assert(ind_ops.size() == 5u);
    assert(ind_ops[0].flags == u8(Op::DrawIndirect) && ind_ops[0].a0 == args_base + 0x40u &&
           ind_ops[0].aux1 == 1u);
    assert(ind_ops[1].flags == u8(Op::DrawIndexIndirect) && ind_ops[1].a0 == args_base + 0x80u &&
           ind_ops[1].aux1 == 1u);
    assert(ind_ops[2].flags == u8(Op::DrawIndirectMulti) && ind_ops[2].a0 == args_base + 0x100u &&
           ind_ops[2].aux1 == 8u);
    assert(ind_ops[3].flags == u8(Op::DrawIndexIndirectMulti) &&
           ind_ops[3].a0 == args_base + 0x200u && ind_ops[3].aux1 == 12u);
    assert(ind_ops[4].flags == u8(Op::DrawIndexIndirectCountMulti) &&
           (ind_ops[4].slice_info & kPlanOpFromIb) != 0u &&
           ind_ops[4].a0 == args_base + 0x400u && ind_ops[4].a1 == count_buf &&
           ind_ops[4].aux1 == 64u);

    // Verify `ReplayPlanState`: `SetBase` updates `indirect_args_addr` and `DrawIndirect*` does NOT
    // clobber `cp.regs` (`ApplyGraphicsRegisterPacket` returns without touching `VgtDrawInitiator`)!
    std::vector<u32> regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    regs[Reg::VgtDrawInitiator] = 0x55667788u;
    u64 out_ind_base = 0;
    ReplayPlanState(plan, regs.data(), regs.size(), nullptr, 0, nullptr, nullptr, &out_ind_base,
                    nullptr);
    assert(out_ind_base == args_base);
    assert(regs[Bank::Context + 0x0180u] == 0x11223344u);
    assert(regs[Bank::Context + 0x0190u] == 0xABCD009Du);
    assert(regs[Reg::VgtDrawInitiator] == 0x55667788u); // Note: VgtDrawInitiator is Context 0xA1FC!
}


struct MockLibTicketTable {
    std::vector<u64> live_addrs{};

    void Add(u64 addr) {
        live_addrs.push_back(addr & 0xFFFFFFFFFFFFull);
    }

    [[nodiscard]] bool Contains(u64 addr) const noexcept {
        const u64 masked = addr & 0xFFFFFFFFFFFFull;
        for (u64 a : live_addrs) { if (a == masked) return true; }
        return false;
    }

    static bool PeekBridge(void* ctx, u64 guest_pkt_va) noexcept {
        return static_cast<const MockLibTicketTable*>(ctx)->Contains(guest_pkt_va);
    }
};

void TestStage4P21MirrorSummaryProvenanceRolloverAndNoStarvation() {
    ResetAssemblerStatsForTest();
    MockLibTicketTable lib_table{};

    // Nested IB called TWICE in the same submission: verifies repeated-IB ticket deduplication!
    std::vector<u32> ib;
        // Inside IB: SetShReg writing VS UD[2..3] (`0x48 + 4 + 2 = 0x4E`)
    EmitPkt(ib, Op::SetShReg, {0x004Eu, 0xCAFE0002u, 0xCAFE0003u});
    const u64 real_ib_va = reinterpret_cast<u64>(ib.data());
    lib_table.Add(real_ib_va); // Ticket on the SetShReg inside `ib`!

    alignas(64) std::array<u32, 16> cond_page{};
    cond_page[0] = 0u; // Skipped COND_EXEC
    const u64 cond_va = reinterpret_cast<u64>(cond_page.data());

    std::vector<u32> dcb;
    dcb.reserve(256);
    // 0: ClearState -> resets all 512 SH words + sets step_rate=1 + stage_enable=0
    EmitPkt(dcb, Op::ClearState, {0u});

    // Span [2 .. span_end):
    const auto span_start = u32(dcb.size());
    // 1) Direct libGnm SetShReg for PS header + PS UD[0..1] (`0x08..0x0D`)
    const u32 ps_hdr_off = u32(dcb.size());
    EmitPkt(dcb, Op::SetShReg, {0x0008u, 0x11110000u, 0x00000001u, 0x22u, 0x33u, 0xAAAA0000u, 0xAAAA0001u});
    // 2) Leading-NOP (`<= 16` dwords) with libGnm ticket on NOP -> PS UD[2] (`0x0E`) gets `ud_lib_set`!
    const u32 lead_nop_off = u32(dcb.size());
    EmitPkt(dcb, Op::Nop, {0u, 0u}); // 3 dwords <= 16
    EmitPkt(dcb, Op::SetShReg, {0x000Eu, 0xAAAA0002u});
    // 3) Oversized NOP run (`> 16` dwords) after ticket -> PS UD[3] (`0x0F`) gets `ud_lib_set = 0`!
    const u32 long_nop_off = u32(dcb.size());
    EmitPkt(dcb, Op::Nop, {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}); // 9 dwords
    EmitPkt(dcb, Op::Nop, {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}); // +9 = 18 dwords > 16 -> clears NOP!
    EmitPkt(dcb, Op::SetShReg, {0x000Fu, 0xEEEE0003u});
    // 4) Raw non-libGnm overwrite of PS UD[1] (`0x0D`) -> clears bit 1 in `ud_lib_set[0]`!
    EmitPkt(dcb, Op::SetShReg, {0x000Du, 0xBBBB0001u});
    // 5) SetContextReg inside span: VGT_INSTANCE_STEP_RATE_0/1 (`0x02A8..0x02A9`)
    EmitPkt(dcb, Op::SetContextReg, {0x02A8u, 4u, 8u});
    // 6) Direct draw inside span
    EmitPkt(dcb, Op::DrawIndexAuto, {3u, 0x2u});
    const auto span_dwords = u32(dcb.size()) - span_start;

    // Outside span:
    // SetContextReg writing VGT_SHADER_STAGES_EN (`0x02D5`)
    EmitPkt(dcb, Op::SetContextReg, {0x02D5u, 0x45u});
    // Call `ib` TWICE: 1st call consumes `real_ib_va` ticket; 2nd call sees ticket already consumed,
    // so the 2nd write to VS UD[2..3] clears `ud_lib_set[1]` bits 2..3 (matching `ScanBuffer`!)
    EmitPkt(dcb, Op::IndirectBuffer, {u32(real_ib_va), u32(real_ib_va >> 32), u32(ib.size())});
    EmitPkt(dcb, Op::IndirectBuffer, {u32(real_ib_va), u32(real_ib_va >> 32), u32(ib.size())});

    // Leading NOP with ticket BEFORE a skipped COND_EXEC: `CondExec` clears `nop_pending`, and
    // skipped SetShReg / SetContextReg inside the `COND_EXEC` body must NOT touch `mirror_summary`!
    const u32 pre_cond_nop_off = u32(dcb.size());
    EmitPkt(dcb, Op::Nop, {0u});
    std::vector<u32> skipped_block;
    EmitPkt(skipped_block, Op::SetShReg, {0x000Cu, 0xDEADDEADu});
    EmitPkt(skipped_block, Op::SetContextReg, {0x02D5u, 0xFFu});
    EmitPkt(dcb, Op::CondExec,
            {u32(cond_va), u32(cond_va >> 32), 0u, u32(skipped_block.size())});
    dcb.insert(dcb.end(), skipped_block.begin(), skipped_block.end());
    // Unmarked SetShReg right after CondExec -> `nop_pending` was cleared by CondExec!
    EmitPkt(dcb, Op::SetShReg, {0x004Cu, 0x77770000u}); // VS UD[0] raw

    const u64 dcb_va = reinterpret_cast<u64>(dcb.data());
    lib_table.Add(dcb_va + u64(ps_hdr_off) * 4u);
    lib_table.Add(dcb_va + u64(lead_nop_off) * 4u);
    lib_table.Add(dcb_va + u64(long_nop_off) * 4u);
    lib_table.Add(dcb_va + u64(pre_cond_nop_off) * 4u);
    // Also place a rollover boundary ticket at `guest_end`!
    const u64 dcb_end_va = dcb_va + u64(dcb.size()) * 4u;
    lib_table.Add(dcb_end_va);

    std::vector<ZeroCpSpanSlice> spans = {
        ZeroCpSpanSlice{.dcb_off = span_start, .dwords = span_dwords, .draws = 1u, .flags = 0u},
    };
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_indirect_buffers = true;
    opts.allow_cond_exec = true;
    opts.max_guest_va_bits = 48;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.peek_lib_set_reg = &MockLibTicketTable::PeekBridge;
    opts.peek_lib_set_reg_ctx = &lib_table;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(dcb_va, dcb, {}, spans, {}, ce, opts, plan);
    assert(plan.Covered());
    assert(plan.mirror_summary.valid);
    assert(plan.mirror_summary.had_clear_state);
    assert(plan.mirror_summary.step_written_mask == 3u);
    assert(plan.mirror_summary.step_rate_0 == 4u);
    assert(plan.mirror_summary.step_rate_1 == 8u);
    assert(plan.mirror_summary.has_stage_enable == 1u);
    assert(plan.mirror_summary.stage_enable == 0x45u);
    assert(plan.mirror_summary.end_boundary_lib_ticket == 1u);

    // PS UD[0..3] written (`0x000F`): UD[0] & UD[2] from libGnm (`0x0005`), UD[1] overwritten raw,
    // UD[3] after >16-dword NOP run (`0`), and skipped COND_EXEC `0xDEADDEAD` never applied!
    assert(plan.mirror_summary.ud_written[0] == 0x000Fu);
    assert(plan.mirror_summary.ud_lib_set[0] == 0x0005u);
    // VS UD[0] (`0x4C`) and VS UD[2..3] (`0x4E..0x4F`) written (`0x000Du`), all raw on final write
    // because the 2nd IB call deduplicated `real_ib_va`!
    assert(plan.mirror_summary.ud_written[1] == 0x000Du);
    assert(plan.mirror_summary.ud_lib_set[1] == 0x0000u);
    // All 6 tickets (`ps_hdr`, `lead_nop`, `long_nop`, `real_ib_va` ONCE, `pre_cond_nop`, `dcb_end`)
    assert(plan.lib_set_reg_tickets.size() == 6u);

    auto lookup_sh = [&](u32 sh_word) -> u32 {
        for (const auto& d : plan.mirror_summary.sh_deltas) {
            if (d.word == sh_word) {
                return d.value;
            }
        }
        return ~0u;
    };
    assert(lookup_sh(0x000Cu) == 0xAAAA0000u); // Not overwritten by skipped `0xDEADDEAD`!
    assert(lookup_sh(0x000Du) == 0xBBBB0001u);
    assert(lookup_sh(0x000Eu) == 0xAAAA0002u);
    assert(lookup_sh(0x004Eu) == 0xCAFE0002u);

    // Scenario 2: Initial rollover transfer (`ud_from_initial_rollover` + `used_initial_rollover`).
    std::vector<u32> roll_dcb;
    EmitPkt(roll_dcb, Op::Nop, {0u, 0u}); // 3 dwords <= 16, no ticket of its own
    EmitPkt(roll_dcb, Op::SetShReg, {0x004Cu, 0x99990001u}); // VS UD[0] inherits initial rollover!
    AssembledSubmissionPlan roll_plan{};
    AssembleOptions roll_opts = opts;
    MockLibTicketTable empty_lib{};
    roll_opts.peek_lib_set_reg = &MockLibTicketTable::PeekBridge;
    roll_opts.peek_lib_set_reg_ctx = &empty_lib;
    AssembleSubmissionPlan(reinterpret_cast<u64>(roll_dcb.data()), roll_dcb, {}, {}, {}, ce,
                           roll_opts, roll_plan);
    assert(roll_plan.Covered());
    assert(roll_plan.mirror_summary.valid);
    assert(roll_plan.mirror_summary.used_initial_rollover == 1u);
    assert(roll_plan.mirror_summary.ud_written[1] == 0x0001u);
    assert(roll_plan.mirror_summary.ud_lib_set[1] == 0x0000u);
    assert(roll_plan.mirror_summary.ud_from_initial_rollover[1] == 0x0001u);

    // Scenario 3: Uncovered / New-Shader Draw MUST NOT mutate `lib_table` or mark summary valid!
    MockLibTicketTable fallback_lib{};
    std::vector<u32> fb_dcb;
    const auto fb_sp_start = u32(fb_dcb.size());
    EmitPkt(fb_dcb, Op::SetShReg, {0x000Cu, 0x12345678u});
    EmitPkt(fb_dcb, Op::DrawIndexAuto, {3u, 0x2u});
    const auto fb_sp_dwords = u32(fb_dcb.size()) - fb_sp_start;
    // Uncovered draw (brand-new uncompiled shader rejected by `GameVkDirect::RecordDraw`):
    const u32 new_sh_off = u32(fb_dcb.size());
    EmitPkt(fb_dcb, Op::SetShReg, {0x0008u, 0xFEED0000u, 0x00000001u});
    EmitPkt(fb_dcb, Op::DrawIndexAuto, {6u, 0x2u}); // NOT in `fb_spans`!

    const u64 fb_va = reinterpret_cast<u64>(fb_dcb.data());
    fallback_lib.Add(fb_va);
    fallback_lib.Add(fb_va + u64(new_sh_off) * 4u);
    std::vector<ZeroCpSpanSlice> fb_spans = {
        ZeroCpSpanSlice{.dcb_off = fb_sp_start, .dwords = fb_sp_dwords, .draws = 1u, .flags = 0u},
    };
    AssembleOptions fb_opts = opts;
    fb_opts.peek_lib_set_reg = &MockLibTicketTable::PeekBridge;
    fb_opts.peek_lib_set_reg_ctx = &fallback_lib;
    AssembledSubmissionPlan fb_plan{};
    AssembleSubmissionPlan(fb_va, fb_dcb, {}, fb_spans, {}, ce, fb_opts, fb_plan);
    assert(!fb_plan.Covered());
    assert(fb_plan.uncovered == UncoveredReason::UncoveredDraw);
    assert(!fb_plan.mirror_summary.valid);
    assert(fallback_lib.live_addrs.size() == 2u); // 100% non-destructive!

    // Scenario 4: Bypassed-scan telemetry counters.
    NoteZeroCpBypassedScans(true, true, false);
    NoteZeroCpBypassedScans(true, false, true);
    const ZeroCpAssemblerStats st = GetAssemblerStats();
    assert(st.draw_prep_skipped == 2u);
    assert(st.game_async_fast_forwarded == 1u);
    assert(st.gnm_ready_fast_forwarded == 1u);
    ResetAssemblerStatsForTest();
}

void TestStage5SpanOcclusionAndColorMaskCoalescing() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* page = static_cast<u8*>(low_page.ptr);
    const u64 zpass_va = reinterpret_cast<u64>(page + 0x100);

    // Build a single coalesced span containing:
    //   EventWrite(ZPASS_DONE begin, zpass_va + 0)
    //   SetContextReg(CB_TARGET_MASK = 0x0)
    //   SetContextReg(DB_DEPTH_CONTROL = 0x02 depth_enable=1, depth_write=0)
    //   DrawIndexAuto(36)
    //   EventWrite(ZPASS_DONE end, zpass_va + 8)
    //   SetContextReg(CB_TARGET_MASK = 0xF)
    //   SetContextReg(DB_DEPTH_CONTROL = 0x06 depth_enable=1, depth_write=1)
    //   SetUconfigReg(VGT_PRIMITIVE_TYPE = TriangleStrip)
    //   DrawIndexAuto(120)
    std::vector<u32> dcb;
    const u32 sp_off = u32(dcb.size());
    EmitPkt(dcb, Op::EventWrite,
            {21u | (1u << 8) /* ZpassDone | IndexZpassDone */, u32(zpass_va), u32(zpass_va >> 32)});
    EmitPkt(dcb, Op::SetContextReg, {0x008Eu, 0x00000000u}); // CB_TARGET_MASK = 0
    EmitPkt(dcb, Op::SetContextReg, {0x0200u, 0x00000002u}); // DB_DEPTH_CONTROL (depth_write=0)
    EmitPkt(dcb, Op::DrawIndexAuto, {36u, 0x2u});
    EmitPkt(dcb, Op::EventWrite,
            {21u | (1u << 8), u32(zpass_va + 8ull), u32((zpass_va + 8ull) >> 32)});
    EmitPkt(dcb, Op::SetContextReg, {0x008Eu, 0x0000000Fu}); // CB_TARGET_MASK = 0xF
    EmitPkt(dcb, Op::SetContextReg, {0x0200u, 0x00000006u}); // DB_DEPTH_CONTROL (depth_write=1)
    EmitPkt(dcb, Op::SetUconfigReg, {0x0242u, 5u});          // VGT_PRIMITIVE_TYPE = TriangleStrip
    EmitPkt(dcb, Op::DrawIndexAuto, {120u, 0x2u});
    const u32 sp_dwords = u32(dcb.size()) - sp_off;

    const std::array<ZeroCpSpanSlice, 1> spans{{
        {.dcb_off = sp_off, .dwords = sp_dwords, .draws = 2u, .flags = 0u},
    }};

    ZeroCpCeState ce{};
    ZeroCpInFlightTracker tracker;
    AssembleOptions opts{};
    opts.allow_predication = true;
    opts.max_guest_va_bits = 40;
    opts.num_counter_pairs = 8u;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.in_flight_tracker = &tracker;

    // 1) With allow_span_occlusion = false (legacy), ZPASS_DONE inside span rejects as UncoveredNonDraw.
    opts.allow_span_occlusion = false;
    AssembledSubmissionPlan legacy_plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, {}, spans, {}, ce, opts,
                           legacy_plan);
    assert(!legacy_plan.Covered() && legacy_plan.uncovered == UncoveredReason::UncoveredNonDraw);

    // 2) With allow_span_occlusion = true (Step 5 / P2-2), the entire pass stays 1 ExecuteSpan!
    opts.allow_span_occlusion = true;
    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, {}, spans, {}, ce, opts, plan);
    assert(plan.Covered());
    assert(plan.total_draws == 2u && plan.span_draws == 2u);
    u32 exec_span_ops = 0;
    for (const PlanOp& op : plan.ops) {
        if (op.kind == PlanOpKind::ExecuteSpan) {
            ++exec_span_ops;
        }
    }
    assert(exec_span_ops == 1u);
    assert(plan.mirror_summary.valid);

    // Verify exported GPU write hazard tracking for the in-span ZPASS_DONE counter addresses:
    assert(plan.exported_writes.size() == 2u);
    assert(plan.exported_writes[0].kind == ExportedMemWrite::Kind::UnknownGpuWrite);
    assert(plan.exported_writes[0].addr == zpass_va && plan.exported_writes[0].bytes == 128u);

    // Verify register state conservation at end of span:
    std::vector<u32> regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    ReplayPlanState(plan, regs.data(), regs.size(), nullptr, 0, nullptr, nullptr, nullptr, nullptr);
    assert(regs[Bank::Context + 0x008Eu] == 0x0000000Fu);
    assert(regs[Bank::Context + 0x0200u] == 0x00000006u);
    assert(regs[Bank::Uconfig + 0x0242u] == 5u);
    assert(regs[Reg::VgtNumIndices] == 120u);

    // 3) Cross-submission hazard: publishing `plan` into `tracker` must cause a
    //    subsequent un-awaited submission that predicates on `zpass_va` to fall back safely!
    tracker.CommitPlanWrites(1ull, plan);
    assert(tracker.PendingCount() == 2u);

    std::vector<u32> pred_dcb;
    EmitPkt(pred_dcb, Op::SetPredication,
            {u32(zpass_va), u32((zpass_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});
    EmitPredicatedPkt(pred_dcb, Op::DrawIndexAuto, {12u, 0x2u});
    AssembledSubmissionPlan pred_plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(pred_dcb.data()), pred_dcb, {}, {}, {}, ce, opts,
                           pred_plan);
    assert(!pred_plan.Covered() && pred_plan.uncovered == UncoveredReason::PredicationActive);
}

void TestPostAuditMultiSlotDeCounterDiffAndCcbIbBounds() {
    ResetRecordStateForTest();
    ResetAssemblerStatsForTest();

    // Part A: Double-buffered CCB ring (`WaitOnDeCounterDiff(2u)`) where `ce_count = 1, de_count = 0`
    // MUST NOT false-stall (`CcbCounterDeadlock`), stalls at `ce_count = 2, de_count = 0`, and
    // unblocks once DE increments `de_count` to 1!
    {
        const u64 ring_va = 0x0000000800200000ull;
        std::vector<u32> ccb;
        EmitPkt(ccb, Op::SetBase, {2u, u32(ring_va), u32(ring_va >> 32)});
        // Slot 0: ce=0, de=0 -> ahead=0 < 2 (no stall)
        EmitPkt(ccb, Op::WaitOnDeCounterDiff, {2u});
        EmitPkt(ccb, Op::WriteConstRam, {0x0000u, 0xCAFE0001u});
        EmitPkt(ccb, Op::DumpConstRamOffset, {0x0000u, 1u, 0x00u});
        EmitPkt(ccb, Op::IncrementCeCounter, {0u}); // ce=1
        // Slot 1: ce=1, de=0 -> ahead=1 < 2 (no stall!)
        EmitPkt(ccb, Op::WaitOnDeCounterDiff, {2u});
        EmitPkt(ccb, Op::WriteConstRam, {0x0010u, 0xCAFE0002u});
        EmitPkt(ccb, Op::DumpConstRamOffset, {0x0010u, 1u, 0x40u});
        EmitPkt(ccb, Op::IncrementCeCounter, {0u}); // ce=2
        // Reuse Slot 0: ce=2, de=0 -> ahead=2 >= 2 (STALLS until DE finishes Slot 0!)
        EmitPkt(ccb, Op::WaitOnDeCounterDiff, {2u});
        EmitPkt(ccb, Op::WriteConstRam, {0x0000u, 0xCAFE0003u});
        EmitPkt(ccb, Op::DumpConstRamOffset, {0x0000u, 1u, 0x00u});
        EmitPkt(ccb, Op::IncrementCeCounter, {0u}); // ce=3

        std::vector<u32> dcb;
        std::vector<ZeroCpSpanSlice> spans;
        // Draw 0 consumes Slot 0, then increments DE (`de=1`, unblocking Slot 0 reuse!)
        EmitPkt(dcb, Op::WaitOnCeCounter, {1u});
        const u32 s0 = u32(dcb.size());
        EmitPkt(dcb, Op::DrawIndexAuto, {3u, 0x2u});
        spans.push_back({.dcb_off = s0, .dwords = u32(dcb.size()) - s0, .draws = 1u});
        EmitPkt(dcb, Op::IncrementDeCounter, {0u}); // de=1

        // Draw 1 consumes Slot 1, then increments DE (`de=2`)
        EmitPkt(dcb, Op::WaitOnCeCounter, {1u});
        const u32 s1 = u32(dcb.size());
        EmitPkt(dcb, Op::DrawIndexAuto, {3u, 0x2u});
        spans.push_back({.dcb_off = s1, .dwords = u32(dcb.size()) - s1, .draws = 1u});
        EmitPkt(dcb, Op::IncrementDeCounter, {0u}); // de=2

        // Draw 2 consumes reused Slot 0 (`0xCAFE0003u`)
        EmitPkt(dcb, Op::WaitOnCeCounter, {1u});
        const u32 s2 = u32(dcb.size());
        EmitPkt(dcb, Op::DrawIndexAuto, {3u, 0x2u});
        spans.push_back({.dcb_off = s2, .dwords = u32(dcb.size()) - s2, .draws = 1u});
        EmitPkt(dcb, Op::IncrementDeCounter, {0u}); // de=3

        ZeroCpCeState init_ce{};
        AssembleOptions opts{};
        opts.min_mapped_guest_va = 0x1000ull;
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, ccb, spans, {}, init_ce,
                               opts, plan);
        assert(plan.Covered());
        assert(plan.ccb_dumps == 3u && plan.ccb_staging_bytes.size() == 12u);
        u32 v0 = 0, v1 = 0, v2 = 0;
        std::memcpy(&v0, plan.ccb_staging_bytes.data() + 0, 4);
        std::memcpy(&v1, plan.ccb_staging_bytes.data() + 4, 4);
        std::memcpy(&v2, plan.ccb_staging_bytes.data() + 8, 4);
        assert(v0 == 0xCAFE0001u && v1 == 0xCAFE0002u && v2 == 0xCAFE0003u);
        assert(plan.final_ce_count == 3u && plan.final_de_count == 3u);

        // Verify exact parity with RunReference:
        auto ref_regs = std::make_unique<std::array<u32, Bank::End>>();
        ref_regs->fill(0u);
        std::array<u32, 80> ref_cs{};
        std::array<u32, 8> ref_cb{};
        u32 ref_db = 0;
        u64 ref_ind = 0;
        ZeroCpCeState ref_ce{};
        ReferenceExecute(dcb, ccb, *ref_regs, ref_cs, ref_cb, ref_db, ref_ind, ref_ce);

        std::vector<u32> got_regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
        std::array<u32, AssembledSubmissionPlan::kComputeWords> got_cs{};
        std::array<u32, 8> got_cb{};
        u32 got_db = 0;
        u64 got_ind = 0;
        ZeroCpCeState got_ce{};
        ReplayPlanState(plan, got_regs.data(), got_regs.size(), got_cs.data(), got_cs.size(),
                        got_cb.data(), &got_db, &got_ind, &got_ce);
        assert(got_ce.constant_ram == ref_ce.constant_ram);
        assert(got_ce.ce_count == ref_ce.ce_count && got_ce.de_count == ref_ce.de_count);
    }

    // Part B: CCB `Op::IndirectBufferConst` 40-bit Orbis VA window and 4-byte alignment checks (`P1-4`)
    {
        ZeroCpCeState ce{};
        AssembleOptions opts{};
        opts.max_guest_va_bits = 40;
        opts.min_mapped_guest_va = 0x100000ull;

        std::vector<u32> dcb{2u << 30};

        // 1) Above 40-bit Orbis VA (`0x10000001000ull`) -> rejected without dereferencing!
        const u64 high_va = (1ull << 40) + 0x1000ull;
        std::vector<u32> ccb_high;
        EmitPkt(ccb_high, Op::IndirectBufferConst, {u32(high_va), u32(high_va >> 32), 4u});
        AssembledSubmissionPlan p_high{};
        AssembleSubmissionPlan(0x200000ull, dcb, ccb_high, {}, {}, ce, opts, p_high);
        assert(!p_high.Covered() && p_high.uncovered == UncoveredReason::CcbUnsupported);
        assert(!AdvanceCeShadowFromCcb(ce, ccb_high, 40u, 0x100000ull));

        // 2) Below `min_mapped_guest_va` (`0x4000ull < 0x100000ull`) -> rejected without dereferencing!
        std::vector<u32> ccb_low;
        EmitPkt(ccb_low, Op::IndirectBufferConst, {0x4000u, 0u, 4u});
        AssembledSubmissionPlan p_low{};
        AssembleSubmissionPlan(0x200000ull, dcb, ccb_low, {}, {}, ce, opts, p_low);
        assert(!p_low.Covered() && p_low.uncovered == UncoveredReason::CcbUnsupported);
        assert(!AdvanceCeShadowFromCcb(ce, ccb_low, 40u, 0x100000ull));

        // 3) Misaligned `ib_addr` (`low bits = 2`) -> rejected cleanly!
        alignas(16) std::array<u32, 4> valid_ib_buf{};
        EmitPkt(dcb, Op::Nop, {0u});
        std::vector<u32> valid_ib;
        EmitPkt(valid_ib, Op::WriteConstRam, {0x20u, 0x778899AAu});
        const u64 valid_va = reinterpret_cast<u64>(valid_ib.data());
        std::vector<u32> ccb_misaligned;
        EmitPkt(ccb_misaligned, Op::IndirectBufferConst,
                {u32(valid_va) | 2u, u32(valid_va >> 32), u32(valid_ib.size())});
        opts.max_guest_va_bits = 48;
        opts.min_mapped_guest_va = 0x1000ull;
        AssembledSubmissionPlan p_mis{};
        AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, ccb_misaligned, {}, {}, ce,
                               opts, p_mis);
        assert(!p_mis.Covered() && p_mis.uncovered == UncoveredReason::CcbUnsupported);
        assert(!AdvanceCeShadowFromCcb(ce, ccb_misaligned, 48u, 0x1000ull));
        (void)valid_ib_buf;

        // 4) Properly aligned mapped `IndirectBufferConst` succeeds in both paths:
        std::vector<u32> ccb_ok;
        EmitPkt(ccb_ok, Op::IndirectBufferConst,
                {u32(valid_va), u32(valid_va >> 32), u32(valid_ib.size())});
        AssembledSubmissionPlan p_ok{};
        AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, ccb_ok, {}, {}, ce, opts,
                               p_ok);
        assert(p_ok.Covered() && p_ok.final_ce_ram != nullptr);
        u32 word = 0;
        std::memcpy(&word, p_ok.final_ce_ram->data() + 0x20u, 4);
        assert(word == 0x778899AAu);

        ZeroCpCeState shadow_ce{};
        assert(AdvanceCeShadowFromCcb(shadow_ce, ccb_ok, 48u, 0x1000ull));
        u32 shadow_word = 0;
        std::memcpy(&shadow_word, shadow_ce.constant_ram.data() + 0x20u, 4);
        assert(shadow_word == 0x778899AAu);
    }
}

void TestStage3ZeroPm4SpanSummaryAndPredecodedCcb() {
    ResetRecordStateForTest();
    ResetAssemblerStatsForTest();

    alignas(64) std::array<u64, 16> zpass_buf{};
    alignas(64) std::array<u32, 8> inline_dst{};
    alignas(64) u64 eop_fence = 0;
    const u64 zpass_va = reinterpret_cast<u64>(zpass_buf.data());
    const u64 inline_va = reinterpret_cast<u64>(inline_dst.data());
    const u64 eop_va = reinterpret_cast<u64>(&eop_fence);
    const u64 ce_ring_va = 0x0000000800400000ull;

    // Paired CCB with SetBase(2), WriteConstRam, DumpConstRamOffset, IncrementCeCounter, WaitOnDeCounterDiff
    std::vector<u32> ccb;
    EmitPkt(ccb, Op::SetBase, {2u, u32(ce_ring_va), u32(ce_ring_va >> 32)});
    EmitPkt(ccb, Op::WaitOnDeCounterDiff, {2u});
    EmitPkt(ccb, Op::WriteConstRam, {0x0040u, 0x11223344u, 0x55667788u});
    EmitPkt(ccb, Op::DumpConstRamOffset, {0x0040u, 2u, 0x80u});
    EmitPkt(ccb, Op::IncrementCeCounter, {0u});

    // Build DCB with pre-span WaitOnCeCounter, complex multi-packet span, and post-span >8B WriteData + EOP
    std::vector<u32> dcb;
    EmitPkt(dcb, Op::WaitOnCeCounter, {1u});
    EmitPkt(dcb, Op::SetContextReg, {0x008Eu, 0x0000000Fu}); // pre-span CB_TARGET_MASK

    const u32 sp_off = u32(dcb.size());
    // Inside span: SH VS/PS user data, step_rate_0/1, stage_enable, CB0 extent hint, streamout flush,
    // ZPASS_DONE occlusion event, compute user data (0x240), and DrawIndex2!
    EmitPkt(dcb, Op::SetShReg, {0x004Cu, 0xAABB0001u, 0xAABB0002u}); // VS_USER_DATA_0..1
    EmitPkt(dcb, Op::SetShReg, {0x000Cu, 0xCCDD0001u});              // PS_USER_DATA_0
    EmitPkt(dcb, Op::SetShReg, {0x0240u, 0xEEFF0099u});              // COMPUTE_USER_DATA_0 (0x2E40)
    EmitPkt(dcb, Op::SetContextReg, {0x02A8u, 4u, 8u});              // STEP_RATE_0=4, STEP_RATE_1=8
    EmitPkt(dcb, Op::SetContextReg, {0x02D5u, 0x00000001u});         // VGT_SHADER_STAGES_EN
    // CB_COLOR0_BASE..+10 (count_field == 0x0B) followed by NOP extent hint 0x04380780 (1920x1080)
    EmitPkt(dcb, Op::SetContextReg,
            {0x0318u, 0x1000u, 0u, 0u, 0u, 0x80u, 0u, 0u, 0u, 0u, 0u, 0u});
    dcb.push_back(0xC0001000u);
    dcb.push_back(0x04380780u);
    EmitPkt(dcb, Op::EventWrite, {31u}); // SoVgtStreamoutFlush -> CpStrmoutCntl |= 1
    EmitPkt(dcb, Op::EventWrite,
            {21u | (1u << 8), u32(zpass_va), u32(zpass_va >> 32)}); // ZPASS_DONE
    EmitPkt(dcb, Op::IndexType, {1u});
    EmitPkt(dcb, Op::NumInstances, {3u});
    const u64 idx_va = 0x0000000912345680ull;
    EmitPkt(dcb, Op::DrawIndex2, {60u, u32(idx_va), u32(idx_va >> 32), 60u, 0u});
    const u32 sp_dwords = u32(dcb.size()) - sp_off;

    // Post-span: IncrementDeCounter + >8B WriteData (16B) + EventWriteEop
    EmitPkt(dcb, Op::IncrementDeCounter, {0u});
    EmitPkt(dcb, Op::WriteData,
            {(2u << 8), u32(inline_va), u32(inline_va >> 32), 0xA1u, 0xA2u, 0xA3u, 0xA4u});
    EmitPkt(dcb, Op::EventWriteEop,
            {4u, u32(eop_va), u32((eop_va >> 32) & 0xFFu) | (2u << 29), 0x77u, 0u});

    ZeroCpCeState init_ce{};
    AssembleOptions raw_opts{};
    raw_opts.allow_span_occlusion = true;
    raw_opts.max_guest_va_bits = 48;
    raw_opts.min_mapped_guest_va = 0x1000ull;
    raw_opts.initial_vgt_dma_base_hi = 0x5A000000u; // upper 24 bits must survive DrawIndex2!
    raw_opts.initial_cp_strmout_cntl = 0x00000010u; // bit 4 must survive |= 1!

    const std::array<ZeroCpSpanSlice, 1> raw_spans{{
        {.dcb_off = sp_off, .dwords = sp_dwords, .draws = 1u, .flags = 1u},
    }};
    AssembledSubmissionPlan ref_plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, ccb, raw_spans, {}, init_ce,
                           raw_opts, ref_plan);
    assert(ref_plan.Covered());

    // Build SpanZeroCpSummary matching PublishBuild:
    SpanZeroCpSummary sum{};
    sum.valid = true;
    sum.has_index_base = true;
    sum.explicit_vgt_dma_base_hi = false;
    sum.final_index_base = idx_va;
    sum.has_index_type = true;
    sum.final_index_type = 1u;
    sum.has_num_instances = true;
    sum.final_num_instances = 3u;
    sum.has_strmout_flush = true;
    sum.reg_deltas = {
        {0x2C0Cu, 0xCCDD0001u},
        {0x2C4Cu, 0xAABB0001u},
        {0x2C4Du, 0xAABB0002u},
        {0x2E40u, 0xEEFF0099u},
        {Reg::VgtDmaBaseHi, u32(idx_va >> 32) & 0xFFu},
        {Reg::VgtDmaBase, u32(idx_va)},
        {Reg::VgtDrawInitiator, 0u},
        {Reg::VgtDmaMaxSize, 60u},
        {Reg::VgtDmaIndexType, 1u},
        {0xA2A8u, 4u},
        {0xA2A9u, 8u},
        {0xA2D5u, 1u},
        {0xA318u, 0x1000u},
        {0xA319u, 0u},
        {0xA31Au, 0u},
        {0xA31Bu, 0u},
        {0xA31Cu, 0x80u},
        {0xA31Du, 0u},
        {0xA31Eu, 0u},
        {0xA31Fu, 0u},
        {0xA320u, 0u},
        {0xA321u, 0u},
        {0xA322u, 0u},
        {Reg::VgtNumIndices, 60u},
        {Reg::VgtNumInstances, 3u},
    };
    sum.extent_hints = {{0u, 0u, 0u, 0x04380780u}};
    sum.occlusion_event_addrs = {zpass_va};

    // Predecode CCB once, then POISON both the entire span interior in DCB AND the raw CCB buffer!
    PredecodedCcb pre_ccb{};
    assert(PredecodeCcb(ccb, init_ce.ce_dst_base, true, 48u, 0x1000ull, pre_ccb));
    assert(pre_ccb.valid && pre_ccb.base_known_for_contracts && pre_ccb.dumps.size() == 1u);
    assert(pre_ccb.dumps[0].dst_addr == ce_ring_va + 0x80ull && pre_ccb.dumps[0].bytes == 8u);

    std::vector<u32> poisoned_dcb = dcb;
    for (u32 k = sp_off; k < sp_off + sp_dwords; ++k) {
        poisoned_dcb[k] = 0xDEADBEEFu; // Type-3 garbage / invalid header if ever read!
    }
    std::vector<u32> poisoned_ccb(ccb.size(), 0xDEADBEEFu);

    const std::array<SpanZeroCpSummary, 1> in_summaries{{sum}};
    const std::array<ZeroCpSpanSlice, 1> in_slices{{
        {.dcb_off = sp_off,
         .dwords = sp_dwords,
         .draws = 1u,
         .flags = SpanSliceFlags::Pack(true, 1u)},
    }};
    const u64 guest_dcb_va = reinterpret_cast<u64>(poisoned_dcb.data());
    PublishSubmitSpanSlices(guest_dcb_va, u32(poisoned_dcb.size()), in_slices, in_summaries);

    std::vector<ZeroCpSpanSlice> out_slices;
    std::vector<SpanZeroCpSummary> out_summaries;
    assert(TakePublishedSubmitSpanSlices(guest_dcb_va, u32(poisoned_dcb.size()), out_slices,
                                         &out_summaries));
    assert(out_slices.size() == 1u && out_summaries.size() == 1u);

    AssembleOptions fast_opts = raw_opts;
    fast_opts.span_summaries = out_summaries;
    fast_opts.predecoded_ccb = &pre_ccb;

    AssembledSubmissionPlan fast_plan{};
    AssembleSubmissionPlan(guest_dcb_va, poisoned_dcb, poisoned_ccb, out_slices, {}, init_ce,
                           fast_opts, fast_plan);
    assert(fast_plan.Covered());
    assert(fast_plan.summarized_spans == 1u && fast_plan.summarized_dwords == sp_dwords);
    assert(fast_plan.op_aux_offs.size() == fast_plan.ops.size());
    assert(!fast_plan.aux_words.empty());

    // Now poison the ENTIRE `poisoned_dcb` (simulating guest ring reuse right after SubmitGfx!)
    std::fill(poisoned_dcb.begin(), poisoned_dcb.end(), 0xFEEDFACEu);

    // Verify 100% bit-identical state conservation & mirror summary against `ref_plan`:
    std::vector<u32> regs_a(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    std::vector<u32> regs_b(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    regs_a[Reg::VgtDmaBaseHi] = 0x5A000000u;
    regs_b[Reg::VgtDmaBaseHi] = 0x5A000000u;
    regs_a[Reg::CpStrmoutCntl] = 0x00000010u;
    regs_b[Reg::CpStrmoutCntl] = 0x00000010u;
    std::array<u32, AssembledSubmissionPlan::kComputeWords> cs_a{}, cs_b{};
    std::array<u32, 8> cb_a{}, cb_b{};
    u32 db_a = 0, db_b = 0;
    u64 ind_a = 0, ind_b = 0;
    ZeroCpCeState ce_a{}, ce_b{};

    ReplayPlanState(ref_plan, regs_a.data(), regs_a.size(), cs_a.data(), cs_a.size(), cb_a.data(),
                    &db_a, &ind_a, &ce_a);
    ReplayPlanState(fast_plan, regs_b.data(), regs_b.size(), cs_b.data(), cs_b.size(), cb_b.data(),
                    &db_b, &ind_b, &ce_b);

    assert(regs_a == regs_b);
    assert(cs_a == cs_b);
    assert(cb_a == cb_b && db_a == db_b && ind_a == ind_b);
    assert(ce_a.constant_ram == ce_b.constant_ram);
    assert(ce_a.ce_dst_base == ce_b.ce_dst_base);
    assert(ce_a.ce_count == ce_b.ce_count && ce_a.de_count == ce_b.de_count);
    assert(fast_plan.final_vgt_dma_base_hi == ref_plan.final_vgt_dma_base_hi);
    assert(fast_plan.final_cp_strmout_cntl == ref_plan.final_cp_strmout_cntl);
    assert(fast_plan.mirror_summary.sh_written == ref_plan.mirror_summary.sh_written);
    assert(fast_plan.mirror_summary.sh_deltas.size() == ref_plan.mirror_summary.sh_deltas.size());
    for (std::size_t i = 0; i < fast_plan.mirror_summary.sh_deltas.size(); ++i) {
        assert(fast_plan.mirror_summary.sh_deltas[i].word ==
               ref_plan.mirror_summary.sh_deltas[i].word);
        assert(fast_plan.mirror_summary.sh_deltas[i].value ==
               ref_plan.mirror_summary.sh_deltas[i].value);
    }
    assert(fast_plan.mirror_summary.step_written_mask == ref_plan.mirror_summary.step_written_mask);
    assert(fast_plan.mirror_summary.step_rate_0 == ref_plan.mirror_summary.step_rate_0);
    assert(fast_plan.mirror_summary.step_rate_1 == ref_plan.mirror_summary.step_rate_1);
    assert(fast_plan.mirror_summary.has_stage_enable == ref_plan.mirror_summary.has_stage_enable);
    assert(fast_plan.mirror_summary.stage_enable == ref_plan.mirror_summary.stage_enable);
    assert(fast_plan.mirror_summary.ud_written == ref_plan.mirror_summary.ud_written);
    assert(fast_plan.exported_writes.size() == ref_plan.exported_writes.size());
    assert(fast_plan.exported_write_bytes == ref_plan.exported_write_bytes);

    ZeroCpCeState pre_shadow_ce{};
    ApplyPredecodedCcbToShadow(pre_shadow_ce, pre_ccb);
    assert(pre_shadow_ce.constant_ram == ce_a.constant_ram);
    assert(pre_shadow_ce.ce_dst_base == ce_a.ce_dst_base);
}


void TestPostAuditRootSpanSnapshotForLateRejectSkipCopy() {
    // Audit Blocker 5.1: When `SubmittedCopy` is skipped (`BB_ZERO_CP_SKIP_COPY=1`), top-level
    // `ExecuteSpan` ops snapshot their PM4 words (+ extent-hint tail up to 24 dwords) into
    // `plan.aux_words` at `plan.op_aux_offs[op_idx]`. Even if the guest immediately overwrites
    // its DCB ring buffer after `SubmitGfx`, late `try_execute_span` failure on the CP thread
    // still has exact immutable PM4 words bounded strictly before subsequent `WriteDataInline`.
    alignas(64) std::array<u32, 8> inline_dst{};
    const u64 inline_va = reinterpret_cast<u64>(inline_dst.data());

    std::vector<u32> dcb;
    EmitPkt(dcb, Op::SetContextReg, {0x008Eu, 0x0000000Fu});
    const u32 sp_off = u32(dcb.size());
    EmitPkt(dcb, Op::SetShReg, {0x004Cu, 0x13572468u});
    EmitPkt(dcb, Op::DrawIndexAuto, {18u, 0x2u});
    const u32 sp_dwords = u32(dcb.size()) - sp_off;
    // Post-span NOP extent hint + >8B WriteDataInline (16 bytes -> also appends to `aux_words`!)
    dcb.push_back(0xC0001000u);
    dcb.push_back(0x04380780u);
    EmitPkt(dcb, Op::WriteData,
            {(2u << 8), u32(inline_va), u32(inline_va >> 32), 0x11u, 0x22u, 0x33u, 0x44u});

    const std::vector<u32> expected_span_words(dcb.begin() + sp_off,
                                               dcb.begin() + sp_off + sp_dwords);
    const std::array<ZeroCpSpanSlice, 1> spans{{
        {.dcb_off = sp_off, .dwords = sp_dwords, .draws = 1u, .flags = 0u},
    }};

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.snapshot_top_spans = true;
    opts.min_mapped_guest_va = 0x1000ull;

    AssembledSubmissionPlan plan{};
    const u64 guest_dcb_va = reinterpret_cast<u64>(dcb.data());
    AssembleSubmissionPlan(guest_dcb_va, dcb, {}, spans, {}, ce, opts, plan);
    assert(plan.Covered());

    // Overwrite live guest DCB ring buffer immediately after submit:
    std::fill(dcb.begin(), dcb.end(), 0xDEADBEEFu);

    std::size_t exec_idx = ~std::size_t{0};
    std::size_t next_aux_idx = ~std::size_t{0};
    for (std::size_t i = 0; i < plan.ops.size(); ++i) {
        if (plan.ops[i].kind == PlanOpKind::ExecuteSpan) {
            exec_idx = i;
        } else if (exec_idx != ~std::size_t{0} && plan.op_aux_offs[i] != ~0u) {
            next_aux_idx = i;
            break;
        }
    }
    assert(exec_idx != ~std::size_t{0});
    assert(next_aux_idx != ~std::size_t{0});
    const u32 span_aux_off = plan.op_aux_offs[exec_idx];
    const u32 next_aux_off = plan.op_aux_offs[next_aux_idx];
    assert(span_aux_off != ~0u && next_aux_off > span_aux_off);
    assert(next_aux_off - span_aux_off >= sp_dwords);
    assert(plan.ops[exec_idx].a0 == guest_dcb_va + u64(sp_off) * 4u);

    for (u32 k = 0; k < sp_dwords; ++k) {
        assert(plan.aux_words[span_aux_off + k] == expected_span_words[k]);
    }
    // Verify post-span WriteDataInline packet (header + 3-word control + 4 data words) is intact:
    assert(plan.aux_words[next_aux_off + 0] == Type3(Op::WriteData, 7u));
    assert(plan.aux_words[next_aux_off + 4] == 0x11u);
    assert(plan.aux_words[next_aux_off + 7] == 0x44u);
}

void TestPostAuditFallbackCondExecRmwShadowConservation() {
    // Audit Blocker 5.2 (Astra repro + GPU-written unresolved COND_EXEC):
    // Submit #1 falls back after writing `VGT_DMA_BASE_HI = 0x08070605`, followed by `COND_EXEC`
    // with `*cond_va == 0` wrapping `SET_CONTEXT_REG(VGT_DMA_BASE_HI, 0x11223344)`, `WriteData`
    // to `phantom_va`, and an `IndirectBuffer` inside the skipped window.
    // Both `RecordFallbackGfxSubmission` and `AdvanceRmwShadowFromDcb` MUST skip the dead window!
    alignas(64) u32 cond_zero = 0u;
    alignas(64) u32 cond_gpu = 1u;
    alignas(64) u32 phantom_target = 0x55555555u;
    const u64 cond_zero_va = reinterpret_cast<u64>(&cond_zero);
    const u64 cond_gpu_va = reinterpret_cast<u64>(&cond_gpu);
    const u64 phantom_va = reinterpret_cast<u64>(&phantom_target);

    auto probe_resolved_u32 = [](const ZeroCpInFlightTracker& trk, u64 addr, u32& out_val,
                                 bool& out_from_tracker) -> bool {
        std::array<u8, 4> buf{};
        std::array<u8, 4> resolved{};
        if (!trk.ResolveBytes(addr, 4u, buf.data(), resolved.data())) {
            return false; // Active UnknownGpuWrite hazard!
        }
        out_from_tracker = (resolved[0] != 0u);
        if (out_from_tracker) {
            std::memcpy(&out_val, buf.data(), 4u);
        }
        return true;
    };

    std::vector<u32> dead_ib;
    EmitPkt(dead_ib, Op::SetContextReg, {0x01F9u, 0x99887766u});
    EmitPkt(dead_ib, Op::WriteData,
            {(2u << 8), u32(phantom_va), u32(phantom_va >> 32), 0xDEADCAFEu});
    const u64 dead_ib_va = reinterpret_cast<u64>(dead_ib.data());

    std::vector<u32> skipped_body;
    EmitPkt(skipped_body, Op::SetContextReg, {0x01F9u, 0x11223344u}); // VGT_DMA_BASE_HI
    EmitPkt(skipped_body, Op::EventWrite, {31u});                     // SoVgtStreamoutFlush
    EmitPkt(skipped_body, Op::IndirectBuffer,
            {u32(dead_ib_va), u32(dead_ib_va >> 32), u32(dead_ib.size())});

    std::vector<u32> fb_dcb;
    EmitPkt(fb_dcb, Op::SetContextReg, {0x01F9u, 0x08070605u});
    EmitPkt(fb_dcb, Op::CondExec,
            {u32(cond_zero_va), u32(cond_zero_va >> 32), 0u, u32(skipped_body.size())});
    fb_dcb.insert(fb_dcb.end(), skipped_body.begin(), skipped_body.end());

    ZeroCpInFlightTracker tracker;
    ZeroCpCeState fb_ce{};
    u32 shadow_vgt_hi = 0u;
    u32 shadow_strmout = 0u;
    bool shadow_pred = false;
    const bool fb_exact = tracker.RecordFallbackGfxSubmission(
        1ull, fb_dcb, {}, fb_ce, shadow_vgt_hi, shadow_strmout, shadow_pred, 8u, 48u, 0x1000ull,
        false);
    assert(fb_exact);
    assert(shadow_vgt_hi == 0x08070605u);
    assert(shadow_strmout == 0u);
    assert(!shadow_pred);

    // Neither `WriteData` inside `dead_ib` nor any phantom write in `skipped_body` was recorded:
    u32 probed_val = 0u;
    bool from_trk = false;
    assert(probe_resolved_u32(tracker, phantom_va, probed_val, from_trk));
    assert(!from_trk);

    // Standalone `AdvanceRmwShadowFromDcb` also skips `COND_EXEC == 0` cleanly:
    u32 adv_vgt_hi = 0u, adv_strmout = 0u;
    bool adv_pred = false;
    assert(AdvanceRmwShadowFromDcb(adv_vgt_hi, adv_strmout, adv_pred, fb_dcb, 48u, 0x1000ull,
                                   false));
    assert(adv_vgt_hi == 0x08070605u && adv_strmout == 0u && !adv_pred);

    // Submit #2 is covered and issues `Op::IndexBase` preserving upper 24 bits of `VgtDmaBaseHi`:
    std::vector<u32> sub2_dcb;
    const u64 idx_addr = 0x00000042AABBCC80ull;
    EmitPkt(sub2_dcb, Op::IndexBase, {u32(idx_addr), u32(idx_addr >> 32)});
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.min_mapped_guest_va = 0x1000ull;
    opts.initial_vgt_dma_base_hi = shadow_vgt_hi;
    opts.initial_cp_strmout_cntl = shadow_strmout;
    AssembledSubmissionPlan plan2{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(sub2_dcb.data()), sub2_dcb, {}, {}, {}, ce, opts,
                           plan2);
    assert(plan2.Covered());
    assert(plan2.final_vgt_dma_base_hi == (0x08070600u | 0x42u));

    // Part B: If `cond_gpu_va` is modified by an in-flight GPU write (`DmaData` dst=memory `0`),
    // `RecordFallbackGfxSubmission` MUST NOT trust CPU RAM (`cond_gpu == 1`), conservatively walks
    // the conditional window for write hazards, and returns `rmw_exact == false` until an
    // unconditional overwrite (`ClearState` or explicit `SetContextReg`) restores exactness!
    std::vector<u32> gpu_wr_dcb;
    EmitPkt(gpu_wr_dcb, Op::DmaData,
            {(2u << 29) /* src_sel=2 data, dst_sel=0 mem */, 0x1234u, 0u, u32(cond_gpu_va), u32(cond_gpu_va >> 32), 4u});
    assert(tracker.RecordFallbackGfxSubmission(2ull, gpu_wr_dcb, {}, fb_ce, shadow_vgt_hi,
                                               shadow_strmout, shadow_pred, 8u, 48u, 0x1000ull,
                                               false));
    assert(!probe_resolved_u32(tracker, cond_gpu_va, probed_val, from_trk)); // UnknownGpuWrite!

    std::vector<u32> ambig_dcb;
    EmitPkt(ambig_dcb, Op::CondExec,
            {u32(cond_gpu_va), u32(cond_gpu_va >> 32), 0u, u32(skipped_body.size())});
    ambig_dcb.insert(ambig_dcb.end(), skipped_body.begin(), skipped_body.end());

    // `RecordFallbackGfxSubmission` returns `false` (`rmw_exact == false`) and conservatively
    // records `phantom_va` inside the unresolved conditional IB as `UnknownGpuWrite` (not staged
    // known data, since the conditional write might or might not execute!):
    const bool ambig_exact = tracker.RecordFallbackGfxSubmission(
        3ull, ambig_dcb, {}, fb_ce, shadow_vgt_hi, shadow_strmout, shadow_pred, 8u, 48u, 0x1000ull,
        false);
    assert(!ambig_exact);
    assert(!probe_resolved_u32(tracker, phantom_va, probed_val, from_trk));

    // An unconditional `ClearState` after the ambiguous `COND_EXEC` deterministically resets
    // `VgtDmaBaseHi`, `CpStrmoutCntl`, and `predication`, restoring `rmw_exact == true`!
    EmitPkt(ambig_dcb, Op::ClearState, {0u});
    const bool recovered_exact = tracker.RecordFallbackGfxSubmission(
        4ull, ambig_dcb, {}, fb_ce, shadow_vgt_hi, shadow_strmout, shadow_pred, 8u, 48u, 0x1000ull,
        false);
    assert(recovered_exact);
    assert(shadow_vgt_hi == 0u && shadow_strmout == 0u && !shadow_pred);
}

void TestPostAuditGfxAscOutOfOrderDecodeRetirement() {
    // Queue-stamp split: GFX submit #10 writes `gfx_flag` via `DmaData` (GPU write hazard) and
    // blocks in GfxQueue before CP decode (`MarkDecoded(10)` NOT called yet). Meanwhile ASC submit
    // #11 dispatches compute + writes `asc_uav`, decodes FIRST (`MarkDecoded(11)` -> `seq = 1`),
    // and finishes on GPU (`RetireDecodedUpTo(1)`). GFX submit #10's write hazard MUST remain
    // active until `MarkDecoded(10)` -> `RetireDecodedUpTo(2)`!
    alignas(64) u32 gfx_flag = 1u;
    alignas(64) u32 asc_uav = 0u;
    const u64 gfx_flag_va = reinterpret_cast<u64>(&gfx_flag);
    const u64 asc_uav_va = reinterpret_cast<u64>(&asc_uav);

    auto has_gpu_hazard = [](const ZeroCpInFlightTracker& trk, u64 addr) -> bool {
        std::array<u8, 4> buf{};
        std::array<u8, 4> resolved{};
        return !trk.ResolveBytes(addr, 4u, buf.data(), resolved.data());
    };

    ZeroCpInFlightTracker tracker;
    ZeroCpCeState ce{};
    u32 vgt_hi = 0u, strmout = 0u;
    bool pred = false;

    std::vector<u32> gfx_dcb;
    EmitPkt(gfx_dcb, Op::DmaData,
            {(2u << 29), 0x5678u, 0u, u32(gfx_flag_va), u32(gfx_flag_va >> 32), 4u});
    tracker.RecordFallbackGfxSubmission(10ull, gfx_dcb, {}, ce, vgt_hi, strmout, pred, 8u, 48u,
                                        0x1000ull, false);

    std::vector<u32> asc_dcb;
    EmitPkt(asc_dcb, Op::WriteData,
            {(2u << 8), u32(asc_uav_va), u32(asc_uav_va >> 32), 7u});
    EmitPkt(asc_dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    tracker.RecordComputeSubmission(11ull, asc_dcb, 48u, 0x1000ull);

    assert(has_gpu_hazard(tracker, gfx_flag_va));
    assert(has_gpu_hazard(tracker, asc_uav_va));
    assert(tracker.HasUnretiredComputeDispatch());

    // ASC #11 decodes first (`seq = 1`) and GPU goes idle at `retired_seq = 1`:
    const u64 seq_asc = tracker.MarkDecoded(11ull);
    assert(seq_asc == 1ull && tracker.CurrentDecodeSeq() == 1ull);
    tracker.RetireDecodedUpTo(seq_asc);

    // ASC #11 is retired, but undecoded GFX #10 MUST still protect `gfx_flag_va`!
    assert(!has_gpu_hazard(tracker, asc_uav_va));
    assert(!tracker.HasUnretiredComputeDispatch());
    assert(has_gpu_hazard(tracker, gfx_flag_va));

    // Now GFX #10 decodes (`seq = 2`) and retires (`RetireDecodedUpTo(2)`):
    const u64 seq_gfx = tracker.MarkDecoded(10ull);
    assert(seq_gfx == 2ull && tracker.CurrentDecodeSeq() == 2ull);
    tracker.RetireDecodedUpTo(seq_gfx);
    assert(!has_gpu_hazard(tracker, gfx_flag_va));
}

void TestPostAuditGuestMemoryCallbacksAndAcquireMemHazard() {
    // 1) Safe guest memory callbacks prevent blind host pointer dereferences on unmapped VAs
    //    and reject premature CPU `CondExec` reads on GPU-modified VRAM mirror addresses.
    struct MockMemEnv {
        u64 allowed_va = 0;
        std::size_t allowed_bytes = 0;
        u64 gpu_dirty_va = 0;
        std::size_t gpu_dirty_bytes = 0;
        u32 blocked_reads = 0;

        static bool ReadBytes(void* ctx, u64 va, void* dst, std::size_t sz) noexcept {
            auto* self = static_cast<MockMemEnv*>(ctx);
            if (va >= self->allowed_va && va + sz <= self->allowed_va + self->allowed_bytes) {
                std::memcpy(dst, reinterpret_cast<const void*>(va), sz);
                return true;
            }
            ++self->blocked_reads;
            return false;
        }
        static bool IsGpuModified(void* ctx, u64 va, std::size_t sz) noexcept {
            auto* self = static_cast<MockMemEnv*>(ctx);
            return va < self->gpu_dirty_va + self->gpu_dirty_bytes &&
                   self->gpu_dirty_va < va + sz;
        }
    };

    alignas(64) u32 mapped_cond = 1u;
    const u64 mapped_cond_va = reinterpret_cast<u64>(&mapped_cond);
    // Synthetic unmapped 40-bit guest VA (`0x00000055DEAD0000`) — dereferencing it directly would
    // immediately SIGSEGV, proving `mem_cb.read_bytes` intercepts every guest read!
    const u64 unmapped_va = 0x00000055DEAD0000ull;

    MockMemEnv env{};
    env.allowed_va = mapped_cond_va;
    env.allowed_bytes = sizeof(mapped_cond);

    GuestMemoryCallbacks mem_cb{};
    mem_cb.read_bytes = &MockMemEnv::ReadBytes;
    mem_cb.read_ctx = &env;
    mem_cb.is_gpu_modified = &MockMemEnv::IsGpuModified;
    mem_cb.gpu_modified_ctx = &env;

    std::vector<u32> unmapped_ib_dcb;
    EmitPkt(unmapped_ib_dcb, Op::IndirectBuffer,
            {u32(unmapped_va), u32(unmapped_va >> 32), 8u});

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_indirect_buffers = true;
    opts.allow_cond_exec = true;
    opts.max_guest_va_bits = 40;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.mem_cb = mem_cb;

    AssembledSubmissionPlan ib_plan{};
    AssembleSubmissionPlan(0x200000ull, unmapped_ib_dcb, {}, {}, {}, ce, opts, ib_plan);
    assert(!ib_plan.Covered() && ib_plan.uncovered == UncoveredReason::IndirectBuffer);
    assert(env.blocked_reads >= 1u);

    ZeroCpInFlightTracker tracker;
    u32 vgt_hi = 0u, strmout = 0u;
    bool pred = false;
    assert(!tracker.RecordFallbackGfxSubmission(1ull, unmapped_ib_dcb, {}, ce, vgt_hi, strmout,
                                                pred, 8u, 40u, 0x1000ull, false, mem_cb));
    assert(!AdvanceRmwShadowFromDcb(vgt_hi, strmout, pred, unmapped_ib_dcb, 40u, 0x1000ull, false,
                                    mem_cb));

    // 2) `is_gpu_modified` blocks premature CPU evaluation of `CondExec` on VRAM mirror data:
    env.gpu_dirty_va = mapped_cond_va;
    env.gpu_dirty_bytes = 4u;
    opts.max_guest_va_bits = 48;

    std::vector<u32> mirror_dcb;
    EmitPkt(mirror_dcb, Op::CondExec, {u32(mapped_cond_va), u32(mapped_cond_va >> 32), 0u, 2u});
    EmitPkt(mirror_dcb, Op::Nop, {0u});
    AssembledSubmissionPlan mirror_plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(mirror_dcb.data()), mirror_dcb, {}, {}, {}, ce,
                           opts, mirror_plan);
    assert(!mirror_plan.Covered() && mirror_plan.uncovered == UncoveredReason::CondExec);

    // 3) Intra-submission `DispatchDirect` + targeted `AcquireMem` (`coher_size`/`coher_base`)
    //    marks the coherent UAV window as `UnknownGpu`, blocking premature `CondExec`!
    env.gpu_dirty_va = 0;
    env.gpu_dirty_bytes = 0;
    const u64 aligned_base = mapped_cond_va & ~0xFFull;
    const u32 coher_size_256 = 1u; // 256 bytes covering `mapped_cond_va`
    const u32 coher_base_256 = u32(aligned_base >> 8);
    const u32 coher_base_hi = u32((aligned_base >> 40) & 0xFFu);

    std::vector<u32> cs_acq_dcb;
    EmitPkt(cs_acq_dcb, Op::SetShReg, {AssembledSubmissionPlan::kComputeShOffset, 1u});
    EmitPkt(cs_acq_dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    EmitPkt(cs_acq_dcb, Op::AcquireMem,
            {0x2EC47FC0u, coher_size_256, 0u, coher_base_256, coher_base_hi, 10u});
    EmitPkt(cs_acq_dcb, Op::CondExec, {u32(mapped_cond_va), u32(mapped_cond_va >> 32), 0u, 2u});
    EmitPkt(cs_acq_dcb, Op::Nop, {0u});

    AssembledSubmissionPlan cs_acq_plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(cs_acq_dcb.data()), cs_acq_dcb, {}, {}, {}, ce,
                           opts, cs_acq_plan);
    assert(!cs_acq_plan.Covered() && cs_acq_plan.uncovered == UncoveredReason::CondExec);
}

void TestV11TrackerOverflow4096And257ComputeDispatches() {
    // Audit v10 #19: 1 write in waiting GFX submit #10 + 4096 writes in submit #11 (evicting #10
    // on default kDefaultMaxEntries = 4096). When #11 decodes and retires first, #10 MUST stay
    // protected (`RetiredStamp() < 10`, `CondExec` rejected) until #10 itself decodes & retires!
    {
        LowVaPage low_page;
        assert(low_page.ptr != nullptr);
        const u64 base_va = reinterpret_cast<u64>(low_page.ptr);
        const u64 target10_va = base_va + 0x000ull;
        const u64 bulk11_base = base_va + 0x100ull;
        *reinterpret_cast<u32*>(target10_va) = 0u;

        ZeroCpInFlightTracker tracker; // default 4096 capacity
        assert(ZeroCpInFlightTracker::kDefaultMaxEntries == 4096u);

        ZeroCpCeState ce{};
        u32 vgt_hi = 0u, strmout = 0u;
        bool pred = false;

        // Submit #10: 1 GPU write to `target10_va` (undecoded, waiting in GfxQueue)
        std::vector<u32> sub10_dcb;
        EmitPkt(sub10_dcb, Op::DmaData,
                {(2u << 29), 0xABCDu, 0u, u32(target10_va), u32(target10_va >> 32), 4u});
        tracker.RecordFallbackGfxSubmission(10ull, sub10_dcb, {}, ce, vgt_hi, strmout, pred, 8u,
                                            40u, 0x1000ull, false);

        // Submit #11: 4096 writes, completely filling `entries_` and evicting #10's entry!
        std::vector<u32> sub11_dcb;
        sub11_dcb.reserve(4096u * 5u);
        for (u32 k = 0; k < 4096u; ++k) {
            const u64 dst = bulk11_base + u64(k & 0x3FFu) * 4ull;
            EmitPkt(sub11_dcb, Op::WriteData, {(2u << 8), u32(dst), u32(dst >> 32), k + 1u});
        }
        tracker.RecordFallbackGfxSubmission(11ull, sub11_dcb, {}, ce, vgt_hi, strmout, pred, 8u,
                                            40u, 0x1000ull, false);
        assert(tracker.PendingCount() == 4096u);

        // Decode & retire ONLY #11:
        const u64 seq11 = tracker.MarkDecoded(11ull);
        tracker.RetireDecodedUpTo(seq11);
        assert(tracker.PendingCount() == 0u);
        // Critical invariant (#19): `RetiredStamp()` MUST NOT jump to 11 past undecoded #10!
        assert(tracker.RetiredStamp() < 10ull);

        std::array<u8, 4> buf{};
        std::array<u8, 4> res{};
        assert(!tracker.ResolveBytes(target10_va, 4u, buf.data(), res.data()));

        AssembleOptions opts{};
        opts.allow_cond_exec = true;
        opts.max_guest_va_bits = 40;
        opts.min_mapped_guest_va = 0x1000ull;
        opts.in_flight_tracker = &tracker;

        std::vector<u32> probe_dcb;
        EmitPkt(probe_dcb, Op::CondExec, {u32(target10_va), u32(target10_va >> 32), 0u, 2u});
        EmitPkt(probe_dcb, Op::Nop, {0u});
        AssembledSubmissionPlan probe_plan{};
        AssembleSubmissionPlan(base_va + 0x2000ull, probe_dcb, {}, {}, {}, ce, opts, probe_plan);
        assert(!probe_plan.Covered() && probe_plan.uncovered == UncoveredReason::CondExec);

        // Now #10 decodes and retires -> hazard clears and `RetiredStamp()` advances to 11!
        const u64 seq10 = tracker.MarkDecoded(10ull);
        tracker.RetireDecodedUpTo(seq10);
        assert(tracker.RetiredStamp() == 11ull);
        assert(tracker.ResolveBytes(target10_va, 4u, buf.data(), res.data()));

        AssembledSubmissionPlan probe_ok{};
        AssembleSubmissionPlan(base_va + 0x2000ull, probe_dcb, {}, {}, {}, ce, opts, probe_ok);
        assert(probe_ok.Covered());
    }

    // Audit v10 #20: 257 compute submissions where #2..#257 finish and #1 is still waiting.
    // `HasUnretiredComputeDispatch()` MUST remain `true` until #1 decodes and retires!
    {
        ZeroCpInFlightTracker tracker;
        std::vector<u32> cs_acb;
        EmitPkt(cs_acb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
        for (u64 s = 1ull; s <= 257ull; ++s) {
            tracker.RecordComputeSubmission(s, cs_acb, 40u, 0x1000ull);
        }
        assert(tracker.HasUnretiredComputeDispatch());

        u64 last_seq = 0;
        for (u64 s = 2ull; s <= 257ull; ++s) {
            last_seq = tracker.MarkDecoded(s);
        }
        tracker.RetireDecodedUpTo(last_seq);
        // #1 is still waiting!
        assert(tracker.HasUnretiredComputeDispatch());
        assert(tracker.RetiredStamp() == 0ull);

        const u64 seq1 = tracker.MarkDecoded(1ull);
        tracker.RetireDecodedUpTo(seq1);
        assert(!tracker.HasUnretiredComputeDispatch());
        assert(tracker.RetiredStamp() == 257ull);
    }
}

void TestV11ComputeChronologyBeforeAndAfterWriteData() {
    // Audit v10 #3 (Section 4.2 table):
    // 1) Default `AssembleOptions` (`strict_compute_cond_sync == true`): `DispatchDirect` followed
    //    by `CondExec(cond_va)` rejects reading stale CPU RAM (`covered=0, evaluated=0`).
    // 2) `WriteData(cond_va, 1)` BEFORE `DispatchDirect`, then `CondExec(cond_va)`: stale pre-
    //    dispatch known write MUST NOT bypass the later `DispatchDirect` (`covered=0, evaluated=0`).
    // 3) `DispatchDirect`, THEN `WriteData(cond_va, 0)` (or `1`), then `CondExec(cond_va)`: newer
    //    known write after dispatch re-enables the fast path (`covered=1, evaluated=1`)!
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    const u64 base_va = reinterpret_cast<u64>(low_page.ptr);
    const u64 cond_va = base_va + 0x100ull;
    *reinterpret_cast<u32*>(cond_va) = 0u;

    ZeroCpCeState ce{};
    AssembleOptions opts{}; // Default `strict_compute_cond_sync == true`!
    assert(opts.strict_compute_cond_sync);
    opts.allow_cond_exec = true;
    opts.max_guest_va_bits = 40;
    opts.min_mapped_guest_va = 0x1000ull;

    // Scenario 1: `DispatchDirect` -> `CondExec(cond_va)` with default options -> rejected!
    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
        EmitPkt(dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 2u});
        EmitPkt(dcb, Op::Nop, {0u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(base_va + 0x400ull, dcb, {}, {}, {}, ce, opts, plan);
        assert(!plan.Covered() && plan.uncovered == UncoveredReason::CondExec);
        assert(plan.cond_exec_evaluated == 0u);
    }

    // Scenario 2: `WriteData(cond_va, 1)` -> `DispatchDirect` -> `CondExec(cond_va)` -> rejected!
    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::WriteData, {(2u << 8), u32(cond_va), u32(cond_va >> 32), 1u});
        EmitPkt(dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
        EmitPkt(dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 2u});
        EmitPkt(dcb, Op::Nop, {0u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(base_va + 0x400ull, dcb, {}, {}, {}, ce, opts, plan);
        assert(!plan.Covered() && plan.uncovered == UncoveredReason::CondExec);
        assert(plan.cond_exec_evaluated == 0u);

        // Fallback walker (`RecordFallbackGfxSubmission`) ALSO refuses to trust pre-dispatch `0`!
        std::vector<u32> fb_dcb;
        EmitPkt(fb_dcb, Op::WriteData, {(2u << 8), u32(cond_va), u32(cond_va >> 32), 0u});
        EmitPkt(fb_dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
        EmitPkt(fb_dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 3u});
        EmitPkt(fb_dcb, Op::SetContextReg, {0x01F9u, 0xCAFEBABEu});
        ZeroCpInFlightTracker fb_trk;
        u32 vgt_hi = 0x12345678u, strmout = 0u;
        bool pred = false;
        const bool fb_exact = fb_trk.RecordFallbackGfxSubmission(
            1ull, fb_dcb, {}, ce, vgt_hi, strmout, pred, 8u, 40u, 0x1000ull, false);
        assert(!fb_exact);
    }

    // Scenario 3: `DispatchDirect` -> `WriteData(cond_va, 0)` -> `CondExec(cond_va)` -> fast path!
    {
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
        EmitPkt(dcb, Op::WriteData, {(2u << 8), u32(cond_va), u32(cond_va >> 32), 0u});
        EmitPkt(dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 2u});
        EmitPkt(dcb, Op::Nop, {0u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(base_va + 0x400ull, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.Covered());
        assert(plan.cond_exec_evaluated == 1u && plan.cond_exec_skipped == 1u);
    }

    // Scenario 4: Inter-submission chronology across `ZeroCpInFlightTracker`:
    {
        ZeroCpInFlightTracker tracker;
        opts.in_flight_tracker = &tracker;

        // Sub 1 writes `1` to `cond_va`, Sub 2 dispatches compute -> Sub 3 `CondExec` MUST reject!
        std::vector<u32> sub1_dcb;
        EmitPkt(sub1_dcb, Op::WriteData, {(2u << 8), u32(cond_va), u32(cond_va >> 32), 1u});
        AssembledSubmissionPlan p1{};
        AssembleSubmissionPlan(base_va + 0x500ull, sub1_dcb, {}, {}, {}, ce, opts, p1);
        assert(p1.Covered());
        tracker.CommitPlanWrites(1ull, p1);

        std::vector<u32> sub2_dcb;
        EmitPkt(sub2_dcb, Op::DispatchDirect, {2u, 1u, 1u, 1u});
        AssembledSubmissionPlan p2{};
        AssembleSubmissionPlan(base_va + 0x600ull, sub2_dcb, {}, {}, {}, ce, opts, p2);
        assert(p2.Covered());
        tracker.CommitPlanWrites(2ull, p2);

        std::vector<u32> sub3_dcb;
        EmitPkt(sub3_dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 2u});
        EmitPkt(sub3_dcb, Op::Nop, {0u});
        AssembledSubmissionPlan p3{};
        AssembleSubmissionPlan(base_va + 0x700ull, sub3_dcb, {}, {}, {}, ce, opts, p3);
        assert(!p3.Covered() && p3.uncovered == UncoveredReason::CondExec);

        // Sub 4 (same GFX stream, newer than Sub 2's dispatch) writes `0` to `cond_va` ->
        // Sub 5 `CondExec` resolves `0` and succeeds!
        std::vector<u32> sub4_dcb;
        EmitPkt(sub4_dcb, Op::WriteData, {(2u << 8), u32(cond_va), u32(cond_va >> 32), 0u});
        AssembledSubmissionPlan p4{};
        AssembleSubmissionPlan(base_va + 0x800ull, sub4_dcb, {}, {}, {}, ce, opts, p4);
        assert(p4.Covered());
        tracker.CommitPlanWrites(4ull, p4);

        AssembledSubmissionPlan p5{};
        AssembleSubmissionPlan(base_va + 0x900ull, sub3_dcb, {}, {}, {}, ce, opts, p5);
        assert(p5.Covered() && p5.cond_exec_skipped == 1u);

        // Sub 6 on asynchronous `AscQueue` dispatches compute -> concurrent async dispatch blocks
        // even Sub 4's GFX `WriteData` until ASC Sub 6 retires!
        tracker.RecordComputeSubmission(6ull, sub2_dcb, 40u, 0x1000ull);
        AssembledSubmissionPlan p6{};
        AssembleSubmissionPlan(base_va + 0xA00ull, sub3_dcb, {}, {}, {}, ce, opts, p6);
        assert(!p6.Covered() && p6.uncovered == UncoveredReason::CondExec);
    }
}

void TestV11NestedIbGpuModifiedAndOverlappingWriteReject() {
    // Audit v10 #22: When a nested `INDIRECT_BUFFER` lies in GPU-modified memory (`is_gpu_modified`
    // returns `true`) or overlaps an active write in `mem_events` / `ZeroCpInFlightTracker`, the
    // assembler MUST query `is_gpu_modified` (`check_calls >= 1`) and reject (`!Covered()`), never
    // trusting stale CPU IB words!
    struct IbGpuCheckEnv {
        u64 dirty_va = 0;
        std::size_t dirty_bytes = 0;
        u32 check_calls = 0;
        static bool IsGpuMod(void* ctx, u64 va, std::size_t sz) noexcept {
            auto* self = static_cast<IbGpuCheckEnv*>(ctx);
            ++self->check_calls;
            return va < self->dirty_va + self->dirty_bytes && self->dirty_va < va + sz;
        }
    };

    std::vector<u32> nested_ib;
    EmitPkt(nested_ib, Op::SetContextReg, {0x01F9u, 0x00005678u}); // VGT_DMA_BASE_HI
    const u64 ib_va = reinterpret_cast<u64>(nested_ib.data());

    std::vector<u32> dcb;
    EmitPkt(dcb, Op::IndirectBuffer, {u32(ib_va), u32(ib_va >> 32), u32(nested_ib.size())});

    IbGpuCheckEnv env{};
    env.dirty_va = ib_va;
    env.dirty_bytes = nested_ib.size() * sizeof(u32);

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_indirect_buffers = true;
    opts.max_guest_va_bits = 48;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.mem_cb.is_gpu_modified = &IbGpuCheckEnv::IsGpuMod;
    opts.mem_cb.gpu_modified_ctx = &env;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, {}, {}, {}, ce, opts, plan);
    assert(env.check_calls >= 1u);
    assert(!plan.Covered() && plan.uncovered == UncoveredReason::IndirectBuffer);
    assert(plan.final_vgt_dma_base_hi == 0u);

    // Clear mirror flag, then taint `ib_va` via an unretired tracker write -> ALSO rejected!
    env.dirty_va = 0;
    env.dirty_bytes = 0;
    ZeroCpInFlightTracker tracker;
    std::vector<u32> dma_to_ib;
    EmitPkt(dma_to_ib, Op::DmaData,
            {(2u << 29), 0x99u, 0u, u32(ib_va), u32(ib_va >> 32), 4u});
    u32 vgt_hi = 0u, strmout = 0u;
    bool pred = false;
    tracker.RecordFallbackGfxSubmission(1ull, dma_to_ib, {}, ce, vgt_hi, strmout, pred, 8u, 48u,
                                        0x1000ull, false);
    opts.in_flight_tracker = &tracker;

    AssembledSubmissionPlan plan_trk{};
    AssembleSubmissionPlan(reinterpret_cast<u64>(dcb.data()), dcb, {}, {}, {}, ce, opts, plan_trk);
    assert(!plan_trk.Covered() && plan_trk.uncovered == UncoveredReason::IndirectBuffer);

    // Fallback walker ALSO marks `rmw_exact == false` when nested IB is tainted by tracker write!
    assert(!tracker.RecordFallbackGfxSubmission(2ull, dcb, {}, ce, vgt_hi, strmout, pred, 8u, 48u,
                                                0x1000ull, false, opts.mem_cb));
}

void TestV11DualCopyAndStagedSpanPointerConsistency() {
    // Audit v10 #18 & #24: Verify that across all 3 ownership modes on late `ExecuteSpan` fallback
    // (`staged-only`, `copy-only`, and `BOTH staged + materialized full copy`), `span_ptr` and
    // `synth_level.begin` ALWAYS reside in the exact same backing array and recover the exact
    // guest packet VA (`guest_dcb_va + (sp_off + pkt_rel) * 4`), plus net copy-savings telemetry!
    ResetAssemblerStatsForTest();

    std::vector<u32> guest_ring;
    EmitPkt(guest_ring, Op::SetContextReg, {0x008Eu, 0xFu}); // 3 dwords before span
    const u32 sp_off = u32(guest_ring.size());
    EmitPkt(guest_ring, Op::SetShReg, {0x004Cu, 0xCAFEu});   // 3 dwords inside span
    const u32 draw_rel_in_span = u32(guest_ring.size()) - sp_off;
    EmitPkt(guest_ring, Op::DrawIndexAuto, {6u, 0x2u});      // draw at `sp_off + 3`
    const u32 sp_dwords = u32(guest_ring.size()) - sp_off;

    const u64 guest_dcb_va = 0x0000000840001000ull;
    const u64 expected_draw_guest_va = guest_dcb_va + u64(sp_off + draw_rel_in_span) * 4ull;

    const std::array<ZeroCpSpanSlice, 1> spans{{
        {.dcb_off = sp_off, .dwords = sp_dwords, .draws = 1u, .flags = 0u},
    }};
    ZeroCpCeState ce{};

    auto verify_replay_mode = [&](bool snapshot_spans, bool have_full_copy) {
        AssembleOptions opts{};
        opts.snapshot_top_spans = snapshot_spans;
        opts.min_mapped_guest_va = 0x1000ull;
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(guest_dcb_va, guest_ring, {}, spans, {}, ce, opts, plan);
        assert(plan.Covered());

        std::vector<u32> full_copy = guest_ring;
        std::size_t exec_idx = ~std::size_t{0};
        for (std::size_t i = 0; i < plan.ops.size(); ++i) {
            if (plan.ops[i].kind == PlanOpKind::ExecuteSpan) {
                exec_idx = i;
                break;
            }
        }
        assert(exec_idx != ~std::size_t{0});
        const PlanOp& op = plan.ops[exec_idx];
        const u32 span_aux_off = plan.op_aux_offs[exec_idx];
        u32 next_aux_off = u32(plan.aux_words.size());
        if (span_aux_off != ~0u) {
            for (std::size_t k = exec_idx + 1u; k < plan.op_aux_offs.size(); ++k) {
                if (plan.op_aux_offs[k] != ~0u) {
                    next_aux_off = plan.op_aux_offs[k];
                    break;
                }
            }
        }
        // Exact v11 `cp_graphics.cpp` single-source rule:
        const bool use_staged_span =
            !have_full_copy && span_aux_off != ~0u && next_aux_off >= span_aux_off &&
            next_aux_off <= plan.aux_words.size() && (next_aux_off - span_aux_off) >= sp_dwords;
        const u32* const span_ptr =
            use_staged_span ? (plan.aux_words.data() + span_aux_off)
                            : (full_copy.data() + sp_off);
        const u32* const level_begin =
            use_staged_span ? span_ptr : full_copy.data();
        const u32* const level_end =
            use_staged_span ? (span_ptr + (next_aux_off - span_aux_off))
                            : (full_copy.data() + full_copy.size());
        const u64 level_guest_base = use_staged_span ? op.a0 : guest_dcb_va;

        // Prove `span_ptr` and `draw_pkt` lie strictly inside `[level_begin, level_end)` of the
        // SAME allocation before subtracting pointers:
        const u32* const draw_pkt = span_ptr + draw_rel_in_span;
        assert(span_ptr >= level_begin && draw_pkt >= level_begin && draw_pkt < level_end);
        const u64 computed_guest_va =
            level_guest_base + u64(draw_pkt - level_begin) * sizeof(u32);
        assert(computed_guest_va == expected_draw_guest_va);
    };

    verify_replay_mode(true, false);  // Mode 1: staged snapshot only (`work.copy == nullptr`)
    verify_replay_mode(false, true);  // Mode 2: full `SubmittedCopy` only
    verify_replay_mode(true, true);   // Mode 3: BOTH staged snapshot AND materialized `work.copy`!

    // Verify net copy-savings + `aux_snapshot_bytes` telemetry (#24):
    NoteZeroCpCopyAndCcbSavings(true, 4000ull, true, 128ull);
    NoteZeroCpCopyAndCcbSavings(false, 0ull, false, 64ull);
    const ZeroCpAssemblerStats st = GetAssemblerStats();
    assert(st.submitted_copy_skipped == 1u);
    assert(st.submitted_copy_bytes_saved == 4000u);
    assert(st.aux_snapshot_bytes == 192u);
    assert(st.predecoded_ccb_commits == 1u);
    ResetAssemblerStatsForTest();
}


void TestV12AscDispatchIndirectAddressLowBitIndependence() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);
    auto* cond_word = reinterpret_cast<u32*>(base_u8 + 0x100);
    *cond_word = 1u;
    const u64 cond_va = base_va + 0x100;

    std::vector<u32> gfx_dcb;
    EmitPkt(gfx_dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 3u});
    EmitPkt(gfx_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 0x1234u});

    // Test both `hi_addr == 0` (bit 0 of body[1] == 0, which v11 missed!) and `hi_addr == 1`:
    for (const u32 hi_addr_word : {0u, 1u}) {
        ZeroCpInFlightTracker tracker;
        std::vector<u32> acb;
        // On compute rings (`cp_compute.cpp:406`), `DispatchIndirect` body is `[addr_lo, addr_hi]`.
        EmitPkt(acb, Op::DispatchIndirect, {0x00200000u, hi_addr_word});
        tracker.RecordComputeSubmission(1u, acb, 40u, 0x1000ull);

        assert(tracker.HasUnretiredComputeDispatch());
        assert(tracker.HasUnretiredAsyncCompute());

        ZeroCpCeState ce{};
        AssembleOptions opts{};
        opts.require_hook_records = false;
        opts.allow_cond_exec = true;
        opts.allow_indirect_buffers = true;
        opts.require_hook_records = false;
    opts.allow_cond_exec = true;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;
        opts.in_flight_tracker = &tracker;
        AssembledSubmissionPlan plan_blocked{};
        AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_blocked);
        assert(!plan_blocked.Covered() && plan_blocked.uncovered == UncoveredReason::CondExec);

        const u64 d1 = tracker.MarkDecoded(1u);
        tracker.RetireDecodedUpTo(d1);
        assert(!tracker.HasUnretiredComputeDispatch());
        assert(!tracker.HasUnretiredAsyncCompute());

        AssembledSubmissionPlan plan_ok{};
        AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_ok);
        assert(plan_ok.Covered());
    }
}

void TestV12ConcurrentAscBlocksLocalGfxWriteData() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);
    auto* cond_word = reinterpret_cast<u32*>(base_u8 + 0x140);
    *cond_word = 0u;
    const u64 cond_va = base_va + 0x140;

    // GFX submission writes `1` locally via Tier-1 `Op::WriteData` and immediately reads `cond_va`
    // in `Op::CondExec`, conditionally modifying `VgtDmaBaseHi` (`0xA1EE`).
    std::vector<u32> gfx_dcb;
    EmitPkt(gfx_dcb, Op::WriteData, {u32(5u << 8), u32(cond_va), u32(cond_va >> 32), 1u});
    EmitPkt(gfx_dcb, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 3u});
    EmitPkt(gfx_dcb, Op::SetContextReg, {Reg::VgtDmaBaseHi - Bank::Context, 0x77u}); // skipped len = 3 dwords

    // Subcase A: Reserved ASC submission (`AllocateAndReserveStamp(..., true)`) even before
    // `RecordComputeSubmission`, AND after `RecordComputeSubmission` with an ASC `WriteData`:
    ZeroCpInFlightTracker tracker;
    std::atomic<u64> seq{0};
    const u64 asc_stamp = tracker.AllocateAndReserveStamp(seq, true);
    assert(asc_stamp == 1u);
    assert(tracker.HasUnretiredAsyncCompute());

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_cond_exec = true;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.in_flight_tracker = &tracker;

    AssembledSubmissionPlan plan_reserved_block{};
    AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_reserved_block);
    assert(!plan_reserved_block.Covered() &&
           plan_reserved_block.uncovered == UncoveredReason::CondExec);

    std::vector<u32> acb_write;
    EmitPkt(acb_write, Op::WriteData, {u32(5u << 8), u32(cond_va), u32(cond_va >> 32), 0u});
    tracker.RecordComputeSubmission(asc_stamp, acb_write, 48u, 0x1000ull);
    assert(!tracker.HasUnretiredAsyncCompute()); // No compute shader, only explicit PM4 write!
    assert(tracker.HasAsyncWriteHazard(cond_va, 4u));
    assert(!tracker.HasAsyncWriteHazard(cond_va + 0x80, 4u)); // Non-overlapping address stays unblocked!

    AssembledSubmissionPlan plan_asc_block{};
    AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_asc_block);
    assert(!plan_asc_block.Covered() && plan_asc_block.uncovered == UncoveredReason::CondExec);

    // Fallback RMW shadow walk must ALSO refuse to trust the local GFX write while ASC is active:
    u32 vgt_hi = 0u, strm = 0u;
    bool pred = false;
    const u64 gfx_fb_stamp = tracker.AllocateAndReserveStamp(seq, false);
    const bool rmw_while_asc = tracker.RecordFallbackGfxSubmission(
        gfx_fb_stamp, gfx_dcb, {}, ce, vgt_hi, strm, pred, 8u, 48u, 0x1000ull, false);
    assert(!rmw_while_asc);

    // Retire both ASC (#1) and fallback GFX (#2):
    const u64 d1 = tracker.MarkDecoded(asc_stamp);
    const u64 d2 = tracker.MarkDecoded(gfx_fb_stamp);
    tracker.RetireDecodedUpTo(d1);
    tracker.RetireDecodedUpTo(d2);
    assert(!tracker.HasUnretiredAsyncCompute());

    // Once `AscQueue` is idle, the exact same local GFX `WriteData -> CondExec` is covered!
    AssembledSubmissionPlan plan_after_asc{};
    AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_after_asc);
    assert(plan_after_asc.Covered());
}

void TestV12AtomicStampReservationPreventsOutOfOrderDrop() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);
    auto* flag_word = reinterpret_cast<u32*>(base_u8 + 0x180);
    *flag_word = 0u; // Stale live RAM says `0` (skip), while GFX #10 writes `1` (execute)!
    const u64 flag_va = base_va + 0x180;

    ZeroCpInFlightTracker tracker;
    tracker.RetireUpTo(9u);
    std::atomic<u64> seq{9u};

    // 1) GFX #10 atomically allocates & reserves `stamp = 10` before assembling its plan:
    const u64 s10 = tracker.AllocateAndReserveStamp(seq, false);
    assert(s10 == 10u);

    // 2) Before GFX #10 calls `CommitPlanWrites`, ASC #11 allocates `11`, records, decodes & retires!
    const u64 s11 = tracker.AllocateAndReserveStamp(seq, true);
    assert(s11 == 11u);
    std::vector<u32> acb11;
    EmitPkt(acb11, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    tracker.RecordComputeSubmission(s11, acb11, 48u, 0x1000ull);
    const u64 d11 = tracker.MarkDecoded(s11);
    tracker.RetireDecodedUpTo(d11);

    // `RetiredStamp()` MUST stay at `9` because reserved GFX #10 has not decoded/retired yet!
    assert(tracker.RetiredStamp() == 9u);

    // 3) GFX #10 finishes assembling its covered plan (`WriteData(flag_va, 1)`) and commits writes:
    std::vector<u32> gfx10_dcb;
    EmitPkt(gfx10_dcb, Op::WriteData, {u32(5u << 8), u32(flag_va), u32(flag_va >> 32), 1u});
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_cond_exec = true;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.in_flight_tracker = &tracker;
    AssembledSubmissionPlan plan10{};
    AssembleSubmissionPlan(base_va, gfx10_dcb, {}, {}, {}, ce, opts, plan10);
    assert(plan10.Covered());
    tracker.CommitPlanWrites(s10, plan10);

    // Verify #10's write was NOT dropped (`10 > RetiredStamp()`) and is visible to GFX #12:
    assert(tracker.PendingCount() == 1u);
    assert(tracker.HasOverlappingWrite(flag_va, 4u));

    std::vector<u32> gfx12_dcb;
    EmitPkt(gfx12_dcb, Op::CondExec, {u32(flag_va), u32(flag_va >> 32), 0u, 3u});
    EmitPkt(gfx12_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 0xBEEFu});
    AssembledSubmissionPlan plan12{};
    AssembleSubmissionPlan(base_va, gfx12_dcb, {}, {}, {}, ce, opts, plan12);
    assert(plan12.Covered());
    bool saw_sh_write = false;
    for (const RegWordDelta& d : plan12.reg_deltas) {
        if (d.word == 0x2C0Cu && d.value == 0xBEEFu) {
            saw_sh_write = true;
        }
    }
    assert(saw_sh_write); // Resolved `1` from GFX #10 instead of stale `0` in live RAM!

    // 4) Once GFX #10 decodes and retires, `RetiredStamp()` advances past both #10 and #11!
    const u64 d10 = tracker.MarkDecoded(s10);
    tracker.RetireDecodedUpTo(d10);
    assert(tracker.RetiredStamp() == 11u);
    assert(tracker.PendingCount() == 0u);
}

void TestV12NestedDcbIbAfterComputeAndCcbPredecodeOverlap() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);

    // Place a valid nested DCB IB at +0x200 and a valid nested CCB IB at +0x400:
    std::vector<u32> nested_dcb;
    EmitPkt(nested_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 0x55AAu});
    auto* nested_dcb_mem = reinterpret_cast<u32*>(base_u8 + 0x200);
    std::memcpy(nested_dcb_mem, nested_dcb.data(), nested_dcb.size() * sizeof(u32));
    const u64 nested_dcb_va = base_va + 0x200;

    std::vector<u32> nested_ccb;
    EmitPkt(nested_ccb, Op::WriteConstRam, {0u, 0x11223344u});
    auto* nested_ccb_mem = reinterpret_cast<u32*>(base_u8 + 0x400);
    std::memcpy(nested_ccb_mem, nested_ccb.data(), nested_ccb.size() * sizeof(u32));
    const u64 nested_ccb_va = base_va + 0x400;

    // --- Part A (§5.4 / #28): Intra- and inter-submission compute dispatch before nested DCB IB ---
    std::vector<u32> cs_then_ib;
    EmitPkt(cs_then_ib, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    EmitPkt(cs_then_ib, Op::IndirectBuffer,
            {u32(nested_dcb_va), u32(nested_dcb_va >> 32), u32(nested_dcb.size())});

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_cond_exec = true;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;

    // 1) Writable nested IB after intra-submission `DispatchDirect` -> REJECTED!
    AssembledSubmissionPlan plan_intra_reject{};
    AssembleSubmissionPlan(base_va, cs_then_ib, {}, {}, {}, ce, opts, plan_intra_reject);
    assert(!plan_intra_reject.Covered() &&
           plan_intra_reject.uncovered == UncoveredReason::IndirectBuffer);

    // 2) Immutable read-only nested IB (`is_read_only` == true) -> COVERED even after compute!
    struct RoCtx {
        u64 ro_va;
        std::size_t ro_bytes;
    } ro_ctx{nested_dcb_va, nested_dcb.size() * sizeof(u32)};
    opts.mem_cb.read_only_ctx = &ro_ctx;
    opts.mem_cb.is_read_only = [](void* ctx, u64 va, std::size_t bytes) noexcept -> bool {
        const auto* c = static_cast<const RoCtx*>(ctx);
        return va >= c->ro_va && (va + bytes) <= (c->ro_va + c->ro_bytes);
    };
    AssembledSubmissionPlan plan_ro_ok{};
    AssembleSubmissionPlan(base_va, cs_then_ib, {}, {}, {}, ce, opts, plan_ro_ok);
    assert(plan_ro_ok.Covered());
    opts.mem_cb = {};

    // 3) Inter-submission unretired compute dispatch in `tracker` -> writable nested IB REJECTED!
    ZeroCpInFlightTracker tracker;
    std::vector<u32> acb_cs;
    EmitPkt(acb_cs, Op::DispatchDirect, {2u, 1u, 1u, 1u});
    tracker.RecordComputeSubmission(1u, acb_cs, 48u, 0x1000ull);
    opts.in_flight_tracker = &tracker;

    std::vector<u32> ib_only;
    EmitPkt(ib_only, Op::IndirectBuffer,
            {u32(nested_dcb_va), u32(nested_dcb_va >> 32), u32(nested_dcb.size())});
    AssembledSubmissionPlan plan_inter_reject{};
    AssembleSubmissionPlan(base_va, ib_only, {}, {}, {}, ce, opts, plan_inter_reject);
    assert(!plan_inter_reject.Covered() &&
           plan_inter_reject.uncovered == UncoveredReason::IndirectBuffer);

    const u64 d1 = tracker.MarkDecoded(1u);
    tracker.RetireDecodedUpTo(d1);

    // --- Part B (§5.4 / #29): All 4 CCB `IndirectBufferConst` walkers check `tracker` ---
    std::vector<u32> dma_to_ccb;
    // `Op::DmaData`: dst_sel=0 (memory), src_sel=2 (data), Overlaps `nested_ccb_va`!
    EmitPkt(dma_to_ccb, Op::WriteData,
            {u32(5u << 8), u32(nested_ccb_va), u32(nested_ccb_va >> 32), 0x99u, 0xAAu});
    AssembledSubmissionPlan dma_plan{};
    AssembleSubmissionPlan(base_va, dma_to_ccb, {}, {}, {}, ce, opts, dma_plan);
    assert(dma_plan.Covered());
    tracker.CommitPlanWrites(2u, dma_plan);
    assert(tracker.HasOverlappingWrite(nested_ccb_va, 8u));

    std::vector<u32> top_ccb;
    EmitPkt(top_ccb, Op::IndirectBufferConst,
            {u32(nested_ccb_va), u32(nested_ccb_va >> 32), u32(nested_ccb.size())});
    std::vector<u32> simple_dcb;
    EmitPkt(simple_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 1u});

    // (1) `PredecodeCcb` with `&tracker` rejects!
    PredecodedCcb pre_blocked{};
    assert(!PredecodeCcb(top_ccb, 0u, true, 48u, 0x1000ull, pre_blocked, {}, &tracker));
    assert(!pre_blocked.valid);

    // (2) `AssembleSubmissionPlan` (`CcbStepper`) with `opts.in_flight_tracker = &tracker` rejects!
    AssembledSubmissionPlan ccb_plan_blocked{};
    AssembleSubmissionPlan(base_va, simple_dcb, top_ccb, {}, {}, ce, opts, ccb_plan_blocked);
    assert(!ccb_plan_blocked.Covered() &&
           ccb_plan_blocked.uncovered == UncoveredReason::CcbUnsupported);

    // (3) `AdvanceCeShadowFromCcb` with `&tracker` rejects!
    ZeroCpCeState ce_adv{};
    assert(!AdvanceCeShadowFromCcb(ce_adv, top_ccb, 48u, 0x1000ull, {}, &tracker));

    // (4) `RecordFallbackGfxSubmission` marks `all_exact == false`!
    u32 vgt_hi = 0u, strm = 0u;
    bool pred = false;
    assert(!tracker.RecordFallbackGfxSubmission(
        3u, simple_dcb, top_ccb, ce_adv, vgt_hi, strm, pred, 8u, 48u, 0x1000ull, false));

    // Retire #2 and #3 -> all 4 CCB walkers immediately succeed again!
    const u64 d2 = tracker.MarkDecoded(2u);
    const u64 d3 = tracker.MarkDecoded(3u);
    tracker.RetireDecodedUpTo(d2);
    tracker.RetireDecodedUpTo(d3);

    PredecodedCcb pre_ok{};
    assert(PredecodeCcb(top_ccb, 0u, true, 48u, 0x1000ull, pre_ok, {}, &tracker) && pre_ok.valid);
    AssembledSubmissionPlan ccb_plan_ok{};
    AssembleSubmissionPlan(base_va, simple_dcb, top_ccb, {}, {}, ce, opts, ccb_plan_ok);
    assert(ccb_plan_ok.Covered());
    assert(AdvanceCeShadowFromCcb(ce_adv, top_ccb, 48u, 0x1000ull, {}, &tracker));
    assert(tracker.RecordFallbackGfxSubmission(
        4u, simple_dcb, top_ccb, ce_adv, vgt_hi, strm, pred, 8u, 48u, 0x1000ull, false));
}

void TestV12ActiveSubmitOverflowSelfHealingOnDrain() {
    ResetAssemblerStatsForTest();
    ZeroCpInFlightTracker tracker;
    tracker.SetMaxActiveSubmitsForTest(8u);

    std::vector<u32> cs_dcb;
    EmitPkt(cs_dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_cond_exec = true;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;

    // Push 20 compute submissions into an 8-slot `active_submits_` deque -> 12 evictions (#1..#12)!
    for (u64 s = 1u; s <= 20u; ++s) {
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x100000ull, cs_dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.Covered());
        tracker.CommitPlanWrites(s, plan);
    }
    assert(tracker.SubmitOverflowCount() == 12u);
    assert(GetAssemblerStats().tracker_submit_overflows == 12u);
    assert(tracker.HasUnretiredComputeDispatch());
    assert(tracker.HasUnretiredAsyncCompute());
    assert(tracker.HasOverlappingWrite(0x200000ull, 4u));

    // Decode & retire #13..#20 FIRST while evicted #1..#12 are still unretired -> MUST stay conservative!
    u64 last_seq = 0u;
    for (u64 s = 13u; s <= 20u; ++s) {
        last_seq = tracker.MarkDecoded(s);
    }
    tracker.RetireDecodedUpTo(last_seq);
    assert(tracker.HasUnretiredComputeDispatch());
    assert(tracker.HasOverlappingWrite(0x200000ull, 4u));
    assert(tracker.RetiredStamp() == 0u);

    // Decode evicted #1..#12 on CPU BEFORE GPU fence signals -> MUST STILL stay conservative!
    for (u64 s = 1u; s <= 12u; ++s) {
        last_seq = tracker.MarkDecoded(s);
    }
    assert(tracker.HasUnretiredComputeDispatch());

    // Now GPU fence completes for #1..#12 -> 100% self-healing WITHOUT `Clear()`!
    tracker.RetireDecodedUpTo(last_seq);
    assert(!tracker.HasUnretiredComputeDispatch());
    assert(!tracker.HasUnretiredAsyncCompute());
    assert(!tracker.HasOverlappingWrite(0x200000ull, 4u));
    assert(tracker.RetiredStamp() == 20u);
    assert(tracker.SubmitOverflowCount() == 12u); // Overflow telemetry preserved!
    ResetAssemblerStatsForTest();
}


void TestV13IntraCcbDumpIntoNestedCcbAndDcbIb() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);

    // Exact Audit v12 §5.1 (#32) reproducer:
    // Nested CCB at `+0x200`: `WRITE_CONST_RAM(offset = 0x20, payload = 0x11111111)`.
    // Packet layout: `[0] = Header(WriteConstRam, 2), [1] = 0x20, [2] = 0x11111111`.
    std::vector<u32> nested_ccb;
    EmitPkt(nested_ccb, Op::WriteConstRam, {0x20u, 0x11111111u});
    auto* nested_ccb_mem = reinterpret_cast<u32*>(base_u8 + 0x200);
    std::memcpy(nested_ccb_mem, nested_ccb.data(), nested_ccb.size() * sizeof(u32));
    const u64 nested_ccb_va = base_va + 0x200;
    const u64 operand_word_va = nested_ccb_va + 2u * sizeof(u32); // `&nested_ccb[2]`

    // Root CCB:
    // 1) `WRITE_CONST_RAM(0, 0x22222222)`
    // 2) `DUMP_CONST_RAM(ram_off=0, num_dw=1, dst=operand_word_va)` -> patches `0x22222222`!
    // 3) `INDIRECT_BUFFER_CONST(nested_ccb_va, 3 dw)`
    std::vector<u32> self_mod_ccb;
    EmitPkt(self_mod_ccb, Op::WriteConstRam, {0u, 0x22222222u});
    EmitPkt(self_mod_ccb, Op::DumpConstRam,
            {0u, 1u, u32(operand_word_va), u32(operand_word_va >> 32)});
    EmitPkt(self_mod_ccb, Op::IndirectBufferConst,
            {u32(nested_ccb_va), u32(nested_ccb_va >> 32), u32(nested_ccb.size())});

    std::vector<u32> simple_dcb;
    EmitPkt(simple_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 0x1234u});

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;

    // 1) `PredecodeCcb` MUST reject (`!pre.valid`):
    PredecodedCcb pre_self_mod{};
    assert(!PredecodeCcb(self_mod_ccb, 0u, true, 48u, 0x1000ull, pre_self_mod));
    assert(!pre_self_mod.valid);

    // 2) `AssembleSubmissionPlan` WITH `&pre_self_mod` MUST reject (even if `pre.ops` were empty):
    opts.predecoded_ccb = &pre_self_mod;
    AssembledSubmissionPlan plan_with_pre{};
    AssembleSubmissionPlan(base_va, simple_dcb, self_mod_ccb, {}, {}, ce, opts, plan_with_pre);
    assert(!plan_with_pre.Covered() && plan_with_pre.uncovered == UncoveredReason::CcbUnsupported);

    // 3) `AssembleSubmissionPlan` WITHOUT `predecoded_ccb` (direct `CcbStepper`) MUST ALSO reject:
    opts.predecoded_ccb = nullptr;
    AssembledSubmissionPlan plan_direct{};
    AssembleSubmissionPlan(base_va, simple_dcb, self_mod_ccb, {}, {}, ce, opts, plan_direct);
    assert(!plan_direct.Covered() && plan_direct.uncovered == UncoveredReason::CcbUnsupported);

    // 4) `AdvanceCeShadowFromCcb` MUST return `false`:
    ZeroCpCeState ce_adv{};
    assert(!AdvanceCeShadowFromCcb(ce_adv, self_mod_ccb, 48u, 0x1000ull));

    // 5) `RecordFallbackGfxSubmission` MUST return `false` (`!all_exact`) AND mark the fallback
    //    submission as having unenumerated IB writes in `tracker` until CP retires it:
    ZeroCpInFlightTracker tracker;
    ZeroCpCeState ce_fb{};
    u32 vgt_hi = 0u, strm = 0u;
    bool pred = false;
    assert(!tracker.RecordFallbackGfxSubmission(
        1u, simple_dcb, self_mod_ccb, ce_fb, vgt_hi, strm, pred, 8u, 48u, 0x1000ull, false));
    assert(tracker.HasOverlappingWrite(base_va + 0x600, 4u)); // Conservative until #1 retires!
    const u64 d1 = tracker.MarkDecoded(1u);
    tracker.RetireDecodedUpTo(d1);
    assert(!tracker.HasOverlappingWrite(base_va + 0x600, 4u));

    // 6) Partial overlap via `DUMP_CONST_RAM_OFFSET` (both known base overlapping last 4 bytes AND
    //    unknown initial base `!initial_base_known`) MUST ALSO reject:
    std::vector<u32> offset_mod_ccb;
    EmitPkt(offset_mod_ccb, Op::SetBase, {2u, u32(nested_ccb_va), u32(nested_ccb_va >> 32)});
    EmitPkt(offset_mod_ccb, Op::DumpConstRamOffset, {0u, 1u, 8u}); // Overlaps `[+8, +12)` of IB!
    EmitPkt(offset_mod_ccb, Op::IndirectBufferConst,
            {u32(nested_ccb_va), u32(nested_ccb_va >> 32), u32(nested_ccb.size())});
    PredecodedCcb pre_off_mod{};
    assert(!PredecodeCcb(offset_mod_ccb, 0u, true, 48u, 0x1000ull, pre_off_mod));
    AssembledSubmissionPlan plan_off_mod{};
    AssembleSubmissionPlan(base_va, simple_dcb, offset_mod_ccb, {}, {}, ce, opts, plan_off_mod);
    assert(!plan_off_mod.Covered() && plan_off_mod.uncovered == UncoveredReason::CcbUnsupported);

    // Unknown `initial_base_known == false` with `DumpConstRamOffset` before `IndirectBufferConst`:
    std::vector<u32> unk_base_ccb;
    EmitPkt(unk_base_ccb, Op::DumpConstRamOffset, {0u, 1u, 0x500u});
    EmitPkt(unk_base_ccb, Op::IndirectBufferConst,
            {u32(nested_ccb_va), u32(nested_ccb_va >> 32), u32(nested_ccb.size())});
    PredecodedCcb pre_unk{};
    assert(!PredecodeCcb(unk_base_ccb, 0u, false, 48u, 0x1000ull, pre_unk));

    // 7) Paired CCB `DumpConstRam` into a nested DCB `IndirectBuffer` MUST ALSO reject:
    std::vector<u32> nested_dcb;
    EmitPkt(nested_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 0x7777u});
    std::memcpy(base_u8 + 0x300, nested_dcb.data(), nested_dcb.size() * sizeof(u32));
    const u64 nested_dcb_va = base_va + 0x300;
    std::vector<u32> ccb_into_dcb;
    EmitPkt(ccb_into_dcb, Op::DumpConstRam,
            {0u, 1u, u32(nested_dcb_va), u32(nested_dcb_va >> 32)});
    std::vector<u32> dcb_with_ib;
    EmitPkt(dcb_with_ib, Op::IndirectBuffer,
            {u32(nested_dcb_va), u32(nested_dcb_va >> 32), u32(nested_dcb.size())});
    AssembledSubmissionPlan plan_ccb_to_dcb{};
    AssembleSubmissionPlan(base_va, dcb_with_ib, ccb_into_dcb, {}, {}, ce, opts, plan_ccb_to_dcb);
    assert(!plan_ccb_to_dcb.Covered() &&
           plan_ccb_to_dcb.uncovered == UncoveredReason::IndirectBuffer);

    // 8) Positive counterpart: Non-overlapping `DumpConstRam` + `DumpConstRamOffset` (to `+0x700`)
    //    followed by `IndirectBufferConst(nested_ccb_va)` keeps 100% fast-path coverage & exact shadow!
    const u64 shader_cb_va = base_va + 0x700;
    std::vector<u32> clean_ccb;
    EmitPkt(clean_ccb, Op::WriteConstRam, {0u, 0x22222222u});
    EmitPkt(clean_ccb, Op::SetBase, {2u, u32(shader_cb_va), u32(shader_cb_va >> 32)});
    EmitPkt(clean_ccb, Op::DumpConstRamOffset, {0u, 1u, 0u});
    EmitPkt(clean_ccb, Op::IndirectBufferConst,
            {u32(nested_ccb_va), u32(nested_ccb_va >> 32), u32(nested_ccb.size())});
    PredecodedCcb pre_clean{};
    assert(PredecodeCcb(clean_ccb, 0u, true, 48u, 0x1000ull, pre_clean) && pre_clean.valid);
    opts.predecoded_ccb = &pre_clean;
    AssembledSubmissionPlan plan_clean_pre{};
    AssembleSubmissionPlan(base_va, simple_dcb, clean_ccb, {}, {}, ce, opts, plan_clean_pre);
    assert(plan_clean_pre.Covered() && plan_clean_pre.final_ce_ram != nullptr);
    u32 ce_at_20 = 0u;
    std::memcpy(&ce_at_20, plan_clean_pre.final_ce_ram->data() + 0x20u, sizeof(u32));
    assert(ce_at_20 == 0x11111111u);

    opts.predecoded_ccb = nullptr;
    AssembledSubmissionPlan plan_clean_direct{};
    AssembleSubmissionPlan(base_va, simple_dcb, clean_ccb, {}, {}, ce, opts, plan_clean_direct);
    assert(plan_clean_direct.Covered());
    assert(AdvanceCeShadowFromCcb(ce_adv, clean_ccb, 48u, 0x1000ull));
    assert(tracker.RecordFallbackGfxSubmission(
        2u, simple_dcb, clean_ccb, ce_fb, vgt_hi, strm, pred, 8u, 48u, 0x1000ull, false));
}

void TestV13ReservedUnrecordedAscBlocksNestedIbsAndEmptyAcbClears() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);

    // Writable nested DCB IB at `+0x200` setting `VgtDmaBaseHi = 0x5678`:
    std::vector<u32> nested_dcb;
    EmitPkt(nested_dcb, Op::SetContextReg, {Reg::VgtDmaBaseHi - Bank::Context, 0x5678u});
    std::memcpy(base_u8 + 0x200, nested_dcb.data(), nested_dcb.size() * sizeof(u32));
    const u64 nested_dcb_va = base_va + 0x200;

    // Writable nested CCB IB at `+0x300`:
    std::vector<u32> nested_ccb;
    EmitPkt(nested_ccb, Op::WriteConstRam, {0u, 0xABCD0001u});
    std::memcpy(base_u8 + 0x300, nested_ccb.data(), nested_ccb.size() * sizeof(u32));
    const u64 nested_ccb_va = base_va + 0x300;

    std::vector<u32> gfx_dcb;
    EmitPkt(gfx_dcb, Op::IndirectBuffer,
            {u32(nested_dcb_va), u32(nested_dcb_va >> 32), u32(nested_dcb.size())});
    std::vector<u32> gfx_ccb;
    EmitPkt(gfx_ccb, Op::IndirectBufferConst,
            {u32(nested_ccb_va), u32(nested_ccb_va >> 32), u32(nested_ccb.size())});
    std::vector<u32> simple_dcb;
    EmitPkt(simple_dcb, Op::SetShReg, {0x2C0Cu - 0x2C00u, 1u});

    // Exact Audit v12 §5.2 (#33) window: `AllocateAndReserveStamp(seq, true)` before `RecordComputeSubmission`:
    ZeroCpInFlightTracker tracker;
    std::atomic<u64> seq{0};
    const u64 s_asc = tracker.AllocateAndReserveStamp(seq, true);
    assert(s_asc == 1u);
    assert(tracker.HasUnretiredAsyncCompute());
    assert(tracker.HasUnretiredComputeDispatch());
    assert(tracker.HasOverlappingWrite(nested_dcb_va, 12u));

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_indirect_buffers = true;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.in_flight_tracker = &tracker;

    // 1) Writable nested DCB IB MUST reject (`!Covered()`) while ASC #1 is reserved-unrecorded:
    AssembledSubmissionPlan plan_dcb_blocked{};
    AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_dcb_blocked);
    assert(!plan_dcb_blocked.Covered() &&
           plan_dcb_blocked.uncovered == UncoveredReason::IndirectBuffer);

    // 2) Writable nested CCB IB MUST reject in `PredecodeCcb`, `AssembleSubmissionPlan`,
    //    `AdvanceCeShadowFromCcb`, and `RecordFallbackGfxSubmission`:
    PredecodedCcb pre_blocked{};
    assert(!PredecodeCcb(gfx_ccb, 0u, true, 48u, 0x1000ull, pre_blocked, {}, &tracker));
    AssembledSubmissionPlan plan_ccb_blocked{};
    AssembleSubmissionPlan(base_va, simple_dcb, gfx_ccb, {}, {}, ce, opts, plan_ccb_blocked);
    assert(!plan_ccb_blocked.Covered() &&
           plan_ccb_blocked.uncovered == UncoveredReason::CcbUnsupported);
    ZeroCpCeState ce_adv{};
    assert(!AdvanceCeShadowFromCcb(ce_adv, gfx_ccb, 48u, 0x1000ull, {}, &tracker));
    u32 vgt_hi = 0u, strm = 0u;
    bool pred = false;
    const u64 s_fb = tracker.AllocateAndReserveStamp(seq, false);
    assert(!tracker.RecordFallbackGfxSubmission(
        s_fb, simple_dcb, gfx_ccb, ce_adv, vgt_hi, strm, pred, 8u, 48u, 0x1000ull, false));
    const u64 dfb = tracker.MarkDecoded(s_fb);
    tracker.RetireDecodedUpTo(dfb);

    // 3) Empty `ACB` passed to `RecordComputeSubmission` (matching `SubmitAsc` without `!acb.empty()`)
    //    immediately closes the unrecorded reservation!
    tracker.RecordComputeSubmission(s_asc, {}, 48u, 0x1000ull);
    assert(!tracker.HasUnretiredAsyncCompute());
    assert(!tracker.HasUnretiredComputeDispatch());
    assert(!tracker.HasOverlappingWrite(nested_dcb_va, 12u));

    AssembledSubmissionPlan plan_dcb_ok{};
    AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_dcb_ok);
    assert(plan_dcb_ok.Covered() && plan_dcb_ok.final_vgt_dma_base_hi == 0x5678u);
    PredecodedCcb pre_ok{};
    assert(PredecodeCcb(gfx_ccb, 0u, true, 48u, 0x1000ull, pre_ok, {}, &tracker) && pre_ok.valid);

    const u64 d1 = tracker.MarkDecoded(s_asc);
    tracker.RetireDecodedUpTo(d1);

    // 4) Explicit ASC writer without compute dispatch (`WriteData` to `nested_dcb_va` only):
    //    blocks `nested_dcb_va` (`overlap`), while allowing non-overlapping `nested_ccb_va`!
    const u64 s_asc2 = tracker.AllocateAndReserveStamp(seq, true);
    std::vector<u32> acb_explicit_wr;
    EmitPkt(acb_explicit_wr, Op::WriteData,
            {u32(5u << 8), u32(nested_dcb_va), u32(nested_dcb_va >> 32), 0x99u});
    tracker.RecordComputeSubmission(s_asc2, acb_explicit_wr, 48u, 0x1000ull);
    assert(!tracker.HasUnretiredComputeDispatch());
    assert(tracker.HasOverlappingWrite(nested_dcb_va, 12u));
    assert(!tracker.HasOverlappingWrite(nested_ccb_va, 12u));

    AssembledSubmissionPlan plan_dcb_ovl{};
    AssembleSubmissionPlan(base_va, gfx_dcb, {}, {}, {}, ce, opts, plan_dcb_ovl);
    assert(!plan_dcb_ovl.Covered() && plan_dcb_ovl.uncovered == UncoveredReason::IndirectBuffer);
    PredecodedCcb pre_non_ovl{};
    assert(PredecodeCcb(gfx_ccb, 0u, true, 48u, 0x1000ull, pre_non_ovl, {}, &tracker) &&
           pre_non_ovl.valid);
}

void TestV13LateCommitAfterEviction16385SelfHeals() {
    // Exact Audit v12 §5.3 (#34) reproducer at BOTH `(limit = 8, count = 9)` and the full
    // production capacity `(limit = 16384, count = 16385)`:
    std::vector<u32> cs_dcb;
    EmitPkt(cs_dcb, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.min_mapped_guest_va = 0x1000ull;
    AssembledSubmissionPlan plan1{};
    AssembleSubmissionPlan(0x100000ull, cs_dcb, {}, {}, {}, ce, opts, plan1);
    assert(plan1.Covered());

    for (const std::size_t cap :
         {std::size_t{8}, ZeroCpInFlightTracker::kDefaultMaxActiveSubmits}) {
        ResetAssemblerStatsForTest();
        ZeroCpInFlightTracker tracker;
        tracker.SetMaxActiveSubmitsForTest(cap);
        const u64 total = static_cast<u64>(cap) + 1u;
        std::atomic<u64> seq{0};

        // 1) Reserve `1 .. cap + 1`: `#1` is evicted when `#(cap + 1)` arrives!
        for (u64 i = 1u; i <= total; ++i) {
            const u64 s = tracker.AllocateAndReserveStamp(seq, false);
            assert(s == i);
        }
        assert(tracker.SubmitOverflowCount() == 1u);

        // 2) Late commit of `#1` AFTER `#1` was evicted (`#34` trigger):
        tracker.CommitPlanWrites(1u, plan1);
        // Must NOT double-evict `#2` or double-count `#1`!
        assert(tracker.SubmitOverflowCount() == 1u);
        assert(tracker.HasUnretiredComputeDispatch());
        assert(tracker.HasOverlappingWrite(0x200000ull, 4u));

        // 3) Decode every stamp `1 .. cap + 1` exactly once and retire the last decode sequence:
        u64 last_decode_seq = 0u;
        for (u64 i = 1u; i <= total; ++i) {
            last_decode_seq = tracker.MarkDecoded(i);
        }
        tracker.RetireDecodedUpTo(last_decode_seq);

        assert(!tracker.HasUnretiredComputeDispatch());
        assert(!tracker.HasUnretiredAsyncCompute());
        assert(!tracker.HasOverlappingWrite(0x200000ull, 4u));
        assert(tracker.RetiredStamp() == total);
        assert(tracker.SubmitOverflowCount() == 1u);
        assert(GetAssemblerStats().tracker_submit_overflows == 1u);
    }
    ResetAssemblerStatsForTest();
}

void TestV13DirectMemorySharedAliasRejectedFromReadOnlyExemption() {
#ifndef _WIN32
    // Exact Audit v12 §5.4 (#35) reproducer using a real `memfd_create` shared physical page
    // mapped twice (`MAP_SHARED` `PROT_READ` at `va_ro` and `PROT_READ | PROT_WRITE` at `va_rw`):
    const int fd = ::memfd_create("bine_v13_alias_test", 0);
    assert(fd >= 0);
    assert(::ftruncate(fd, 4096) == 0);

    void* ptr_ro = ::mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0);
    void* ptr_rw = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(ptr_ro != MAP_FAILED && ptr_rw != MAP_FAILED);

    LowVaPage flex_ro_page;
    assert(flex_ro_page.ptr != nullptr);

    std::vector<u32> nested_ib;
    EmitPkt(nested_ib, Op::SetShReg, {0x2C0Cu - 0x2C00u, 0x1111u});
    std::memcpy(ptr_rw, nested_ib.data(), nested_ib.size() * sizeof(u32));
    std::memcpy(flex_ro_page.ptr, nested_ib.data(), nested_ib.size() * sizeof(u32));

    const u64 va_ro = reinterpret_cast<u64>(ptr_ro);
    const u64 va_rw = reinterpret_cast<u64>(ptr_rw);
    const u64 va_flex_ro = reinterpret_cast<u64>(flex_ro_page.ptr);

    struct MockVma {
        u64 start;
        u64 end;
        std::int32_t prot;
        std::int32_t type; // `>= 0`: KIND_DIRECT (`MAP_SHARED` aliasable), `-1`: non-direct
    };
    struct MockVmaTable {
        std::array<MockVma, 3> vmas;
    } table{{{
        {va_ro, va_ro + 4096u, 0x11 /* CPU_R | GPU_R */, 0 /* KIND_DIRECT */},
        {va_rw, va_rw + 4096u, 0x33 /* CPU_RW | GPU_RW */, 0 /* KIND_DIRECT */},
        {va_flex_ro, va_flex_ro + 4096u, 0x11 /* CPU_R | GPU_R */, -1 /* KIND_FLEXIBLE */},
    }}};

    const GuestVmaInfoQueryFn query_vma = [](void* ctx, u64 va, std::int32_t* out_prot,
                                             std::int32_t* out_type, u64* out_end) noexcept {
        const auto* t = static_cast<const MockVmaTable*>(ctx);
        for (const MockVma& v : t->vmas) {
            if (va >= v.start && va < v.end) {
                *out_prot = v.prot;
                *out_type = v.type;
                *out_end = v.end;
                return true;
            }
        }
        return false;
    };

    // Verify the production `IsVmaRangeUnaliasedReadOnly` predicate directly:
    assert(!IsVmaRangeUnaliasedReadOnly(query_vma, &table, va_ro, 12u));       // Direct RO -> 0!
    assert(!IsVmaRangeUnaliasedReadOnly(query_vma, &table, va_rw, 12u));       // Direct RW -> 0!
    assert(IsVmaRangeUnaliasedReadOnly(query_vma, &table, va_flex_ro, 12u));   // Non-direct RO -> 1!

    // Wire `IsVmaRangeUnaliasedReadOnly` into `opts.mem_cb.is_read_only` with an active compute
    // dispatch in `tracker`:
    ZeroCpInFlightTracker tracker;
    std::vector<u32> acb_cs;
    EmitPkt(acb_cs, Op::DispatchDirect, {1u, 1u, 1u, 1u});
    tracker.RecordComputeSubmission(1u, acb_cs, 63u, 0x1000ull);

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.require_hook_records = false;
    opts.allow_indirect_buffers = true;
    opts.max_guest_va_bits = 63u;
    opts.min_mapped_guest_va = 0x1000ull;
    opts.in_flight_tracker = &tracker;
    opts.mem_cb.read_only_ctx = &table;
    opts.mem_cb.is_read_only = [](void* ctx, u64 va, std::size_t bytes) noexcept {
        const auto* t = static_cast<const MockVmaTable*>(ctx);
        for (const MockVma& v : t->vmas) {
            if (va >= v.start && va < v.end) {
                return IsVmaRangeUnaliasedReadOnly(
                    [](void* c2, u64 qva, std::int32_t* p, std::int32_t* ty, u64* e) noexcept {
                        const auto* t2 = static_cast<const MockVmaTable*>(c2);
                        for (const MockVma& mv : t2->vmas) {
                            if (qva >= mv.start && qva < mv.end) {
                                *p = mv.prot;
                                *ty = mv.type;
                                *e = mv.end;
                                return true;
                            }
                        }
                        return false;
                    },
                    const_cast<MockVmaTable*>(t), va, bytes);
            }
        }
        return false;
    };

    // 1) `va_ro` (`KIND_DIRECT`) MUST be rejected so mutating `ptr_rw` to `0x2222` never leaves a
    //    stale `0x1111` plan!
    std::vector<u32> dcb_direct_ro;
    EmitPkt(dcb_direct_ro, Op::IndirectBuffer,
            {u32(va_ro), u32(va_ro >> 32), u32(nested_ib.size())});
    AssembledSubmissionPlan plan_direct_ro{};
    AssembleSubmissionPlan(va_flex_ro, dcb_direct_ro, {}, {}, {}, ce, opts, plan_direct_ro);
    assert(!plan_direct_ro.Covered() &&
           plan_direct_ro.uncovered == UncoveredReason::IndirectBuffer);

    // Mutate via `ptr_rw` and confirm shared backing really changed under `ptr_ro`:
    static_cast<u32*>(ptr_rw)[2] = 0x2222u;
    assert(static_cast<const volatile u32*>(ptr_ro)[2] == 0x2222u);

    // 2) `va_flex_ro` (unaliased `type == -1` RO mapping) STILL passes on the fast path!
    std::vector<u32> dcb_flex_ro;
    EmitPkt(dcb_flex_ro, Op::IndirectBuffer,
            {u32(va_flex_ro), u32(va_flex_ro >> 32), u32(nested_ib.size())});
    AssembledSubmissionPlan plan_flex_ro{};
    AssembleSubmissionPlan(va_flex_ro, dcb_flex_ro, {}, {}, {}, ce, opts, plan_flex_ro);
    assert(plan_flex_ro.Covered());

    ::munmap(ptr_ro, 4096);
    ::munmap(ptr_rw, 4096);
    ::close(fd);
#endif
}

void TestV13AcbLocalWriteIntoNestedAcbIbMarksCompute() {
    LowVaPage low_page;
    assert(low_page.ptr != nullptr);
    auto* base_u8 = static_cast<u8*>(low_page.ptr);
    const u64 base_va = reinterpret_cast<u64>(base_u8);

    // Exact Audit v12 §5.5 (#36) reproducer:
    // Nested ACB at `+0x200` has `DispatchDirect` with `body[3] = 0` (disabled in initial RAM).
    // Layout: `[0] = Header(DispatchDirect, 4), [1]=1, [2]=1, [3]=1, [4]=0`.
    std::vector<u32> nested_acb;
    EmitPkt(nested_acb, Op::DispatchDirect, {1u, 1u, 1u, 0u});
    std::memcpy(base_u8 + 0x200, nested_acb.data(), nested_acb.size() * sizeof(u32));
    const u64 nested_acb_va = base_va + 0x200;
    const u64 init_word_va = nested_acb_va + 4u * sizeof(u32); // `&nested_acb[4]` (`body[3]`)
    const u64 other_uav_va = base_va + 0x500;

    // Root ACB writes `1` into `init_word_va` via `WriteData` and calls `IndirectBuffer(nested_acb_va)`:
    std::vector<u32> self_mod_acb;
    EmitPkt(self_mod_acb, Op::WriteData,
            {u32(5u << 8), u32(init_word_va), u32(init_word_va >> 32), 1u});
    EmitPkt(self_mod_acb, Op::IndirectBuffer,
            {u32(nested_acb_va), u32(nested_acb_va >> 32), u32(nested_acb.size())});

    ZeroCpInFlightTracker tracker;
    std::atomic<u64> seq{0};
    const u64 s1 = tracker.AllocateAndReserveStamp(seq, true);
    tracker.RecordComputeSubmission(s1, self_mod_acb, 48u, 0x1000ull);

    // MUST detect the local write into `nested_acb` and flag compute + async hazard on ALL addresses!
    assert(tracker.HasUnretiredComputeDispatch());
    assert(tracker.HasUnretiredAsyncCompute());
    assert(tracker.HasAsyncWriteHazard(other_uav_va, 4u));

    const u64 d1 = tracker.MarkDecoded(s1);
    tracker.RetireDecodedUpTo(d1);
    assert(!tracker.HasUnretiredComputeDispatch());

    // Positive counterpart: non-overlapping `WriteData` (`+0x600`) + clean nested ACB IB (`body[3]=0`)
    // preceded by `AllocateAndReserveStamp` MUST snapshot cleanly (`ignore_unrecorded_stamp = s2`)
    // and NOT set `has_compute`!
    const u64 unrelated_wr_va = base_va + 0x600;
    std::vector<u32> clean_acb;
    EmitPkt(clean_acb, Op::WriteData,
            {u32(5u << 8), u32(unrelated_wr_va), u32(unrelated_wr_va >> 32), 0x42u});
    EmitPkt(clean_acb, Op::IndirectBuffer,
            {u32(nested_acb_va), u32(nested_acb_va >> 32), u32(nested_acb.size())});

    const u64 s2 = tracker.AllocateAndReserveStamp(seq, true);
    tracker.RecordComputeSubmission(s2, clean_acb, 48u, 0x1000ull);
    assert(!tracker.HasUnretiredComputeDispatch());
    assert(!tracker.HasUnretiredAsyncCompute());
    assert(tracker.HasAsyncWriteHazard(unrelated_wr_va, 4u));
    assert(!tracker.HasAsyncWriteHazard(other_uav_va, 4u));
}

int main() {
    TestCoveredMultiPassWithVersionedCeAndStateConservation();
    TestFallbackVerdictsAndNonBlockingQueue();
    TestWaitRegMemAbove40BitsAndZeroCopyEmptyCcb();
    TestPostSpanRegSegmentExactDcbOff();
    TestStage2ReleaseMemFenceAndCcbRecordsVerify();
    TestStage3MultiLevelIndirectBufferCallAndChain();
    TestStage3CondExecSkipTakenAndHazards();
    TestStage3SetPredicationModesAndConservation();
    TestStage4InterSubmissionInFlightTrackerAndHazards();
    TestStage4AllFiveDrawIndirectOpcodesAndStateConservation();
    TestStage4P21MirrorSummaryProvenanceRolloverAndNoStarvation();
    TestStage5SpanOcclusionAndColorMaskCoalescing();
    TestPostAuditMultiSlotDeCounterDiffAndCcbIbBounds();
    TestStage3ZeroPm4SpanSummaryAndPredecodedCcb();
    TestPostAuditRootSpanSnapshotForLateRejectSkipCopy();
    TestPostAuditFallbackCondExecRmwShadowConservation();
    TestPostAuditGfxAscOutOfOrderDecodeRetirement();
    TestPostAuditGuestMemoryCallbacksAndAcquireMemHazard();
    TestV11TrackerOverflow4096And257ComputeDispatches();
    TestV11ComputeChronologyBeforeAndAfterWriteData();
    TestV11NestedIbGpuModifiedAndOverlappingWriteReject();
    TestV11DualCopyAndStagedSpanPointerConsistency();
    TestV12AscDispatchIndirectAddressLowBitIndependence();
    TestV12ConcurrentAscBlocksLocalGfxWriteData();
    TestV12AtomicStampReservationPreventsOutOfOrderDrop();
    TestV12NestedDcbIbAfterComputeAndCcbPredecodeOverlap();
    TestV12ActiveSubmitOverflowSelfHealingOnDrain();
    TestV13IntraCcbDumpIntoNestedCcbAndDcbIb();
    TestV13ReservedUnrecordedAscBlocksNestedIbsAndEmptyAcbClears();
    TestV13LateCommitAfterEviction16385SelfHeals();
    TestV13DirectMemorySharedAliasRejectedFromReadOnlyExemption();
    TestV13AcbLocalWriteIntoNestedAcbIbMarksCompute();
    // Stage 4: verify SpanZeroCpSummary indirect_args conservation + SetIndirectArgsBase PlanOp
    // emission across summarized indirect-draw spans AND ApplyRegSegment ordering before
    // InlinePredicatedDraw (enabling 100% self-contained RunZeroCpPlan without Graphics() calls).
    {
        LowVaPage low_page;
        assert(low_page.ptr != nullptr);
        auto* base_u8 = static_cast<u8*>(low_page.ptr);
        const u64 base_va = reinterpret_cast<u64>(base_u8);
        constexpr u64 kValid = 0x8000000000000000ull;
        auto* zpass_vis = reinterpret_cast<u64*>(base_u8 + 0x100);
        for (u32 p = 0; p < 8u; ++p) {
            zpass_vis[p * 2 + 0] = kValid | 200ull;
            zpass_vis[p * 2 + 1] = kValid | (p == 2u ? 250ull : 200ull);
        }
        const u64 pred_va = base_va + 0x100;

        std::vector<u32> dcb;
        // 1) Activate ZPass predication (DrawIfTrue=1, ZPass=1<<16) -> KnownDraw
        EmitPkt(dcb, Op::SetPredication,
                {u32(pred_va), u32((pred_va >> 32) & 0xFFu) | (1u << 8) | (1u << 16)});

        // 2) Summarized span containing SetBase(1) + DrawIndexIndirect, poisoned with 0xDEADBEEF!
        const u32 span_off = u32(dcb.size());
        const u32 span_dw = 11u;
        for (u32 k = 0; k < span_dw; ++k) {
            dcb.push_back(0xDEADBEEFu);
        }
        SpanZeroCpSummary sum{};
        sum.valid = true;
        sum.has_indirect_args = true;
        sum.final_indirect_args = base_va + 0x400ull;
        sum.reg_deltas.push_back(SpanZeroCpRegDelta{0xA2D5u, 0xFu});

        // 3) Predicated DrawIndex2 (predicated=true -> KnownDraw -> InlinePredicatedDraw)
        dcb.push_back(Type3(Op::DrawIndex2, 5u, true));
        dcb.push_back(64u);                   // max_size
        dcb.push_back(u32(base_va + 0x800u)); // index_base_lo
        dcb.push_back(u32((base_va + 0x800u) >> 32));
        dcb.push_back(36u);                   // num_indices
        dcb.push_back(0x2u);                  // draw_initiator

        // 4) Enable compute initiator & emit trailing DispatchIndirect (inherits base_va + 0x400!)
        EmitPkt(dcb, Op::SetShReg, {AssembledSubmissionPlan::kComputeShOffset, 1u});
        EmitPkt(dcb, Op::DispatchIndirect, {0x40u, 1u});

        std::vector<SpanZeroCpSummary> sums{sum};
        std::vector<ZeroCpSpanSlice> spans{{
            .dcb_off = span_off,
            .dwords = span_dw,
            .draws = 1u,
            .flags = SpanSliceFlags::Pack(false, 1u),
        }};

        AssembleOptions opts{};
        opts.span_summaries = sums;
        opts.allow_predication = true;
        opts.allow_indirect_draws = true;
        opts.min_mapped_guest_va = 0x1000ull;

        ZeroCpCeState init_ce{};
        AssembledSubmissionPlan plan{};
        const u64 guest_dcb_va = base_va + 0x900ull;
        AssembleSubmissionPlan(guest_dcb_va, dcb, {}, spans, {}, init_ce, opts, plan);
        assert(plan.Covered());
        assert(plan.summarized_spans == 1u);
        assert(plan.inline_predicated_draws == 1u);
        assert(plan.has_final_indirect_args);
        assert(plan.final_indirect_args_addr == base_va + 0x400ull);

        // Verify ApplyRegSegment precedes InlinePredicatedDraw and SetIndirectArgsBase precedes DispatchIndirect!
        int reg_before_pred_draw = -1;
        int pred_draw_idx = -1;
        int set_ind_idx = -1;
        int disp_ind_idx = -1;
        for (std::size_t oi = 0; oi < plan.ops.size(); ++oi) {
            if (plan.ops[oi].kind == PlanOpKind::ApplyRegSegment && pred_draw_idx < 0) {
                reg_before_pred_draw = int(oi);
            } else if (plan.ops[oi].kind == PlanOpKind::InlinePredicatedDraw) {
                pred_draw_idx = int(oi);
            } else if (plan.ops[oi].kind == PlanOpKind::SetIndirectArgsBase &&
                       plan.ops[oi].a0 == base_va + 0x400ull) {
                set_ind_idx = int(oi);
            } else if (plan.ops[oi].kind == PlanOpKind::DispatchIndirect) {
                disp_ind_idx = int(oi);
            }
        }
        assert(reg_before_pred_draw >= 0 && pred_draw_idx > reg_before_pred_draw);
        assert(set_ind_idx >= 0 && disp_ind_idx > set_ind_idx);

        // Poison DCB completely before ReplayPlanState to prove zero guest-word dependence!
        std::fill(dcb.begin(), dcb.end(), 0xFEEDFACEu);
        std::vector<u32> sim_regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
        std::array<u32, AssembledSubmissionPlan::kComputeWords> sim_cs{};
        std::array<u32, 8> sim_cb{};
        u32 sim_db = 0u;
        u64 sim_ind = 0u;
        ZeroCpCeState sim_ce{};
        ReplayPlanState(plan, sim_regs.data(), sim_regs.size(), sim_cs.data(), sim_cs.size(),
                        sim_cb.data(), &sim_db, &sim_ind, &sim_ce);
        assert(sim_ind == base_va + 0x400ull);
        assert(sim_regs[Reg::VgtNumIndices] == 36u);
    }
    {
        // Regression test: allow_inline_draws emits PlanOpKind::InlineDraw instead of UncoveredDraw.
        std::vector<u32> dcb;
        EmitPkt(dcb, Op::DrawIndexAuto, {12u, 0u});
        ZeroCpCeState ce{};
        AssembleOptions opts{};
        opts.require_hook_records = false;
        opts.allow_inline_draws = true;
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x200000ull, dcb, {}, {}, {}, ce, opts, plan);
        assert(plan.Covered());
        assert(plan.inline_uncovered_draws == 1u);
        bool saw_inline = false;
        for (const PlanOp& op : plan.ops) {
            if (op.kind == PlanOpKind::InlineDraw) {
                saw_inline = true;
            }
        }
        assert(saw_inline);
        plan.ClearForReuse();
        assert(plan.inline_uncovered_draws == 0u);
        assert(plan.ops.empty());
    }
    {
        // Regression test (A.5.8): mutable nested IndirectBuffer after an unmet WaitRegMem must be
        // rejected with UnmetWaitLabel BEFORE reading nested IB memory!
        struct MockIbWaitMem {
            u32 label_word = 0u;
            std::vector<u32> nested_ib;
        } mock_mem;
        EmitPkt(mock_mem.nested_ib, Op::DrawIndexAuto, {3u, 0u});
        constexpr u64 label_va = 0x500000ull; // 40-bit Orbis guest VA
        constexpr u64 ib_va = 0x600000ull;
        std::vector<u32> dcb;
        // WaitRegMem: mem-space=1 (bit 4), func=3 (equal), poll addr, ref=1, mask=0xFFFFFFFF, interval=4
        EmitPkt(dcb, Op::WaitRegMem,
                {0x12u, u32(label_va), u32(label_va >> 32), 1u, 0xFFFFFFFFu, 4u});
        EmitPkt(dcb, Op::IndirectBuffer,
                {u32(ib_va), u32(ib_va >> 32), u32(mock_mem.nested_ib.size())});
        ZeroCpCeState ce{};
        AssembleOptions opts{};
        opts.require_hook_records = false;
        opts.allow_indirect_buffers = true;
        opts.reject_unmet_waits = true;
        opts.mem_cb.read_ctx = &mock_mem;
        opts.mem_cb.read_bytes = [](void* ctx, u64 va, void* dst, std::size_t len) noexcept -> bool {
            auto* m = static_cast<MockIbWaitMem*>(ctx);
            if (va == 0x500000ull && len == sizeof(u32)) {
                std::memcpy(dst, &m->label_word, sizeof(u32));
                return true;
            }
            if (va == 0x600000ull && len == m->nested_ib.size() * sizeof(u32)) {
                std::memcpy(dst, m->nested_ib.data(), len);
                return true;
            }
            return false;
        };
        opts.mem_cb.is_read_only = [](void*, u64, std::size_t) noexcept -> bool { return false; };
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x300000ull, dcb, {}, {}, {}, ce, opts, plan);
        assert(!plan.Covered());
        assert(plan.uncovered == UncoveredReason::UnmetWaitLabel);

        // Proven read-only nested IB after unmet WaitRegMem IS allowed:
        opts.mem_cb.is_read_only = [](void*, u64, std::size_t) noexcept -> bool { return true; };
        opts.allow_inline_draws = true;
        AssembledSubmissionPlan plan_ro{};
        AssembleSubmissionPlan(0x300000ull, dcb, {}, {}, {}, ce, opts, plan_ro);
        assert(plan_ro.Covered());
    }
#ifndef _WIN32
    {
        // Default On + explicit =0 / =off rollback for BB_ZERO_CP_ASSEMBLER and BB_ZERO_CP alias.
        unsetenv("BB_ZERO_CP_ASSEMBLER");
        unsetenv("BB_ZERO_CP");
        bb_env_invalidate_cache();
        assert(ParseAssemblerEnvModeForTest() == AssemblerMode::On);
        assert(GetAssemblerMode() == AssemblerMode::On);

        setenv("BB_ZERO_CP_ASSEMBLER", "", 1);
        bb_env_invalidate_cache();
        assert(ParseAssemblerEnvModeForTest() == AssemblerMode::On);

        for (const char* off_val : {"0", "off", "OFF"}) {
            setenv("BB_ZERO_CP_ASSEMBLER", off_val, 1);
            bb_env_invalidate_cache();
            assert(ParseAssemblerEnvModeForTest() == AssemblerMode::Off);
        }
        for (const char* dry_val : {"dry_run", "DRY_RUN", "verify", "VERIFY"}) {
            setenv("BB_ZERO_CP_ASSEMBLER", dry_val, 1);
            bb_env_invalidate_cache();
            assert(ParseAssemblerEnvModeForTest() == AssemblerMode::DryRun);
        }
        for (const char* on_val : {"1", "on", "ON", "true"}) {
            setenv("BB_ZERO_CP_ASSEMBLER", on_val, 1);
            bb_env_invalidate_cache();
            assert(ParseAssemblerEnvModeForTest() == AssemblerMode::On);
        }

        unsetenv("BB_ZERO_CP_ASSEMBLER");
        for (const char* off_val : {"0", "off", "OFF"}) {
            setenv("BB_ZERO_CP", off_val, 1);
            bb_env_invalidate_cache();
            assert(ParseAssemblerEnvModeForTest() == AssemblerMode::Off);
        }
        setenv("BB_ZERO_CP", "dry_run", 1);
        bb_env_invalidate_cache();
        assert(ParseAssemblerEnvModeForTest() == AssemblerMode::DryRun);
        setenv("BB_ZERO_CP", "1", 1);
        bb_env_invalidate_cache();
        assert(ParseAssemblerEnvModeForTest() == AssemblerMode::On);

        unsetenv("BB_ZERO_CP_ASSEMBLER");
        unsetenv("BB_ZERO_CP");
        bb_env_invalidate_cache();
    }
#endif
    std::puts("PASS: zero-cp-assembler-test");
    return 0;
}

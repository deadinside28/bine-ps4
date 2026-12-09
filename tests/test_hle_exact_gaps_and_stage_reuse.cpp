// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <cstdio>
#include <memory>

#include "cp/cp_pm4.h"
#include "gnm_lib/gnm_hle_direct_state.h"
#include "render/game_vk_recorder.h"
#include "render/game_vk_stream.h"
#include "render/v2_ready.h"
#include "render/v2_ready_flat.h"
#include "render/v2_ready_reads.h"
#include "shim/bbport_toggles.h"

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

void TestVSharpPlan() {
    using Vulkan::ShaderV2::DescriptorBinding;
    using Vulkan::ShaderV2::DescriptorKind;
    using Vulkan::V2BindTables::BuildVSharpPlan;
    using Vulkan::V2BindTables::StagedTable;
    using Vulkan::V2BindTables::VSharpPlanKind;
    using Vulkan::V2Ready::FillVSharpDescriptorForTest;
    using Vulkan::V2ReadyReads::FlatChunkSink;
    using Vulkan::V2ReadyReads::SpanChunkDedupSet;
    using Vulkan::V2ReadyReads::SpanDedupReadSummary;
    using Vulkan::V2Ready::SetVSharpPlanForTest;
    using Shader::AbiV2::ReadyFlatBufferSlot;

    // Helper to build a valid 4-dword Gcn::Buffer V# (stride=4, num_records=16 -> size=64B).
    const auto make_vsharp = [](u64 base_va, u32 stride, u32 num_records) {
        std::array<u32, 4> w{};
        w[0] = u32(base_va);
        w[1] = u32((base_va >> 32) & 0xFFFFu) | ((stride & 0x3FFFu) << 16);
        w[2] = num_records;
        w[3] = 0x00020000u; // non-zero word3
        return w;
    };

    // Host backing memory for 1-level SRT and 2-level nested SRT.
    struct GuestBuf {
        std::array<u32, 64> srt1{};
        std::array<u32, 64> srt2{};
    };
    GuestBuf guest{};
    static u64 g_begin = 0;
    static u64 g_end = 0;
    g_begin = reinterpret_cast<u64>(&guest);
    g_end = g_begin + sizeof(guest);
    BineGuestMemoryOps mem_ops{};
    bine_guest_memory_ops_init(&mem_ops);
    mem_ops.is_mapped = +[](std::uint64_t address, std::uint64_t size) -> int {
        return address >= g_begin && address + size <= g_end;
    };
    mem_ops.memory_generation = +[]() -> const std::uint64_t* {
        static const std::uint64_t gen = 3;
        return &gen;
    };
    BineHost::RegisterGuestMemory(&mem_ops);

    const auto run_compare = [&](const char* label, const DescriptorBinding& desc,
                                 std::span<const u32> ud, std::span<const StagedTable> staged,
                                 bool expect_unknown, bool expect_recorded) {
        std::array<ReadyFlatBufferSlot, 8> out0{}, out1{};
        std::array<ReadyFlatBufferSlot, 8> ext0{}, ext1{};
        SpanChunkDedupSet dedup0{}, dedup1{};
        SpanDedupReadSummary sum0{}, sum1{};
        FlatChunkSink sink0{&dedup0, &sum0};
        FlatChunkSink sink1{&dedup1, &sum1};
        SetVSharpPlanForTest(0);
        FillVSharpDescriptorForTest(nullptr, &sink0, desc, ud, out0, ext0, staged);
        SetVSharpPlanForTest(1);
        FillVSharpDescriptorForTest(nullptr, &sink1, desc, ud, out1, ext1, staged);

        const bool slots_eq =
            std::memcmp(out0.data(), out1.data(), sizeof(out0)) == 0 &&
            std::memcmp(ext0.data(), ext1.data(), sizeof(ext0)) == 0;
        const bool sink_eq = sum0.has_unknown == sum1.has_unknown &&
                             sum0.unknown_reason == sum1.unknown_reason &&
                             sum0.unique_chunks == sum1.unique_chunks &&
                             sink0.saw_vsharp == sink1.saw_vsharp;
        Check(slots_eq, label);
        Check(sink_eq, label);
        Check(sum1.has_unknown == expect_unknown, label);
        Check((!sum1.unique_chunks.empty()) == expect_recorded, label);
    };

    // 1. Direct contiguous UD (table_mask == 0, source = 2..5).
    {
        DescriptorBinding desc{};
        desc.kind = DescriptorKind::StorageBuffer;
        desc.dwords = 4;
        desc.table_index = 1;
        for (u32 i = 0; i < 4; ++i) {
            desc.source[i] = 2u + i;
        }
        Check(BuildVSharpPlan(desc, 0u).kind == VSharpPlanKind::DirectUdContig,
              "vsharp_plan: DirectUdContig classified");
        const auto v = make_vsharp(0x10001000ull, 4u, 16u);
        const std::array<u32, 16> ud{0, 0, v[0], v[1], v[2], v[3]};
        run_compare("vsharp_plan: DirectUdContig eq", desc, ud, {}, false, true);
    }

    // 2. 1-level SRT (contiguous table_offset 16..28, root = 0).
    {
        DescriptorBinding desc{};
        desc.kind = DescriptorKind::StorageBuffer;
        desc.dwords = 4;
        desc.table_index = 9; // goes to out_ext[1]
        desc.table_mask = 0xFu;
        for (u32 i = 0; i < 4; ++i) {
            desc.source[i] = 0u;
            desc.table_offset[i] = 16u + i * 4u;
        }
        Check(BuildVSharpPlan(desc, 0u).kind == VSharpPlanKind::OneLevelSrt,
              "vsharp_plan: OneLevelSrt classified");
        const auto v = make_vsharp(0x20002000ull, 8u, 8u);
        for (u32 i = 0; i < 4; ++i) {
            guest.srt1[4u + i] = v[i];
        }
        const u64 srt1_va = reinterpret_cast<u64>(guest.srt1.data());
        const std::array<u32, 16> ud{u32(srt1_va), u32(srt1_va >> 32)};
        run_compare("vsharp_plan: OneLevelSrt eq", desc, ud, {}, false, true);

        // 3. Staged data priority over guest memory (even when UD points to unmapped 0xDEAD0000).
        const auto v_staged = make_vsharp(0x30003000ull, 4u, 32u);
        std::array<u32, 8> staged_buf{};
        for (u32 i = 0; i < 4; ++i) {
            staged_buf[4u + i] = v_staged[i];
        }
        const StagedTable staged_tbl{
            .root = 0u,
            .data = reinterpret_cast<const u8*>(staged_buf.data()),
            .size = sizeof(staged_buf),
        };
        const std::array<u32, 16> bad_ud{0xDEAD0000u, 0u};
        run_compare("vsharp_plan: Staged priority eq", desc, bad_ud,
                    std::span<const StagedTable>{&staged_tbl, 1u}, false, true);

        // 4. Unmapped / overflow -> MarkUnknown(3).
        run_compare("vsharp_plan: Unmapped -> MarkUnknown eq", desc, bad_ud, {}, true, false);
    }

    // 5. Complex fallback: 2-level nested SRT (nested_mask != 0) -> Fallback -> V2BindTables::Resolve.
    {
        DescriptorBinding desc{};
        desc.kind = DescriptorKind::StorageBuffer;
        desc.dwords = 4;
        desc.table_index = 2;
        desc.table_mask = 0xFu;
        desc.nested_mask = 0xFu;
        const u64 srt2_va = reinterpret_cast<u64>(guest.srt2.data());
        guest.srt1[0] = u32(srt2_va);
        guest.srt1[1] = u32(srt2_va >> 32);
        const auto v = make_vsharp(0x40004000ull, 4u, 64u);
        for (u32 i = 0; i < 4; ++i) {
            guest.srt2[2u + i] = v[i];
            desc.source[i] = 0u;
            desc.ptr_offset[i] = 0u;
            desc.table_offset[i] = 8u + i * 4u;
        }
        Check(BuildVSharpPlan(desc, 0u).kind == VSharpPlanKind::Fallback,
              "vsharp_plan: Nested SRT -> Fallback classified");
        const u64 srt1_va = reinterpret_cast<u64>(guest.srt1.data());
        const std::array<u32, 16> ud{u32(srt1_va), u32(srt1_va >> 32)};
        run_compare("vsharp_plan: Nested SRT Fallback eq", desc, ud, {}, false, true);
    }

    SetVSharpPlanForTest(-1);
}
} // namespace

int main() {
    TestExactGaps();
    TestVSharpPlan();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_hle_exact_gaps_and_stage_reuse\n");
    return 0;
}

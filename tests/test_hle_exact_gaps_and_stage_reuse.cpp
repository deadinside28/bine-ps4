// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <cstdio>
#include <memory>

#include "cp/cp_pm4.h"
#include "gnm_lib/gnm_hle_direct_state.h"
#include "memory/chunk_epoch.h"
#include "render/bindless.h"
#include "render/game_vk_caches.h"
#include "render/game_vk_directory.h"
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

void TestStageResReuse() {
    using GVK::DrawResTags;
    using GVK::HostRowIndices;
    using GVK::ResCache;
    using GVK::ProgramWitness;
    using GVK::WitnessResource;

    const ResCache::Epoch epoch{
        .table_epoch = Vulkan::V2Ready::CurrentEpoch(),
        .invalidation_epoch = Vulkan::V2Ready::InvalidationEpoch(),
        .release_epoch = Vulkan::Bindless::TableResetEpoch(),
    };

    // Build a VS witness with 1 direct-UD SampledImage (ordinal 0, UD slots 0..7).
    ProgramWitness vs_wit{};
    vs_wit.valid = true;
    vs_wit.ready_res_cacheable = true;
    vs_wit.ready_res_ud_mask = 0x00FFu;
    {
        WitnessResource r{};
        r.kind = u8(Vulkan::ShaderV2::DescriptorKind::SampledImage);
        r.dwords = 8;
        r.usage = 1;
        r.table_mask = 0;
        r.bindless_kind = 1;
        r.ordinal = 0;
        r.expected_spec_key = 0x101u;
        for (u32 i = 0; i < 8; ++i) {
            r.source[i] = i;
        }
        vs_wit.ready_resources.push_back(r);
    }

    // Build a PS witness with 1 direct-UD SampledImage (ordinal 1, UD slots 0..7).
    ProgramWitness ps_wit_a{};
    ps_wit_a.valid = true;
    ps_wit_a.ready_res_cacheable = true;
    ps_wit_a.ready_res_ud_mask = 0x00FFu;
    {
        WitnessResource r{};
        r.kind = u8(Vulkan::ShaderV2::DescriptorKind::SampledImage);
        r.dwords = 8;
        r.usage = 1;
        r.table_mask = 0;
        r.bindless_kind = 1;
        r.ordinal = 1;
        r.expected_spec_key = 0x202u;
        for (u32 i = 0; i < 8; ++i) {
            r.source[i] = i;
        }
        ps_wit_a.ready_resources.push_back(r);
    }

    // Second PS witness (simulates PS material change while VS stays the same).
    ProgramWitness ps_wit_b = ps_wit_a;
    ps_wit_b.ready_resources[0].ordinal = 2;
    ps_wit_b.ready_resources[0].expected_spec_key = 0x303u;

    const std::array<u32, 16> vs_ud{10, 11, 12, 13, 14, 15, 16, 17};
    const std::array<u32, 16> ps_ud_a{20, 21, 22, 23, 24, 25, 26, 27};
    const std::array<u32, 16> ps_ud_b{30, 31, 32, 33, 34, 35, 36, 37};
    const std::array<u32, 1> vs_spec{0x101u};
    const std::array<u32, 1> ps_spec_a{0x202u};
    const std::array<u32, 1> ps_spec_b{0x303u};

    const auto seed_res_cache = [&](ResCache& rc) {
        const ResCache::ImageKey vs_key{{10, 11, 12, 13, 14, 15, 16, 17}, 0x101u, 1, 1, false};
        rc.StoreImage(vs_key, epoch, /*image_tag=*/17u,
                      BbResources::ReadyValues::ImageWriteGen(17u), /*required_seq=*/111ull, false,
                      /*table_slot=*/5u);
        const ResCache::ImageKey ps_key_a{{20, 21, 22, 23, 24, 25, 26, 27}, 0x202u, 1, 1, false};
        rc.StoreImage(ps_key_a, epoch, /*image_tag=*/18u,
                      BbResources::ReadyValues::ImageWriteGen(18u), /*required_seq=*/222ull, false,
                      /*table_slot=*/6u);
        const ResCache::ImageKey ps_key_b{{30, 31, 32, 33, 34, 35, 36, 37}, 0x303u, 1, 1, false};
        rc.StoreImage(ps_key_b, epoch, /*image_tag=*/19u,
                      BbResources::ReadyValues::ImageWriteGen(19u), /*required_seq=*/333ull, false,
                      /*table_slot=*/7u);
    };

    // Equivalence: BB_GAME_VK_STAGE_RES_REUSE=0 vs =1 (including PS change with same VS).
    ResCache rc_off{};
    seed_res_cache(rc_off);
    ResCache rc_on{};
    seed_res_cache(rc_on);

    const auto run_pair = [&](int mode, ResCache& rc, const ProgramWitness& ps_w,
                              std::span<const u32> ps_s, std::span<const u32> ps_u, u64& out_seq,
                              u32& out_imgs, u32& out_smps, DrawResTags& out_tags,
                              HostRowIndices& out_host) {
        GVK::SetStageResReuseForTest(mode);
        out_seq = 0;
        out_imgs = 0;
        out_smps = 0;
        out_tags.Clear();
        out_host = HostRowIndices{};
        const int r1 = GVK::RegisterStageResReuseForTest(
            vs_wit, vs_spec, vs_ud, 8u, rc, out_seq, out_imgs, out_smps, &out_tags, &out_host);
        const int r2 = GVK::RegisterStageResReuseForTest(
            ps_w, ps_s, ps_u, 0u, rc, out_seq, out_imgs, out_smps, &out_tags, &out_host);
        return r1 == 0 && r2 == 0;
    };

    u64 seq0 = 0, seq1 = 0;
    u32 img0 = 0, img1 = 0, smp0 = 0, smp1 = 0;
    DrawResTags tags0{}, tags1{};
    HostRowIndices host0{}, host1{};

    // Draw 1: VS + PS_A
    Check(run_pair(0, rc_off, ps_wit_a, ps_spec_a, ps_ud_a, seq0, img0, smp0, tags0, host0),
          "stage_reuse: draw1 mode=0 ok");
    Check(run_pair(1, rc_on, ps_wit_a, ps_spec_a, ps_ud_a, seq1, img1, smp1, tags1, host1),
          "stage_reuse: draw1 mode=1 ok");
    Check(seq0 == seq1 && img0 == img1 && smp0 == smp1 && tags0.count == tags1.count &&
              host0.images == host1.images,
          "stage_reuse: draw1 mode=0 vs =1 equivalent");

    // Draw 2: same VS, changed PS_B -> VS hits StageResCache, PS_B misses and resolves.
    // Also verify GC-touch on VS hit by advancing BbStats::coarse_second.
    BbStats::coarse_second.store(55u, std::memory_order_relaxed);
    Check(run_pair(0, rc_off, ps_wit_b, ps_spec_b, ps_ud_b, seq0, img0, smp0, tags0, host0),
          "stage_reuse: draw2 mode=0 ok");
    Check(run_pair(1, rc_on, ps_wit_b, ps_spec_b, ps_ud_b, seq1, img1, smp1, tags1, host1),
          "stage_reuse: draw2 mode=1 ok");
    Check(seq0 == seq1 && seq1 == 333ull && img0 == img1 && img1 == 2u &&
              host0.images == host1.images && host1.images[8] == 5u && host1.images[2] == 7u,
          "stage_reuse: draw2 (PS changed, VS reused) mode=0 vs =1 equivalent");
    Check(Vulkan::V2Ready::IsImageUsedWithinSeconds(VideoCore::ImageId{16u}, 55u, 0u),
          "stage_reuse: GC NoteImageTagUsed called on VS StageResCache hit");

    // Epoch change -> StageResCache miss: store updated VS entry under new epoch and verify miss.
    // Simulate by changing ImageWriteGen or ResCache entry with a new SRT stamp:
    // Here we test SRT stamp invalidation on a witness with an external SRT root.
    static u64 mock_begin = 0;
    static u64 mock_end = 0;
    std::array<u32, 8> srt_buf{40, 41, 42, 43, 44, 45, 46, 47};
    mock_begin = reinterpret_cast<u64>(srt_buf.data());
    mock_end = mock_begin + sizeof(srt_buf);
    BineGuestMemoryOps mem_ops{};
    bine_guest_memory_ops_init(&mem_ops);
    mem_ops.is_mapped = +[](std::uint64_t address, std::uint64_t size) -> int {
        return address >= mock_begin && address + size <= mock_end;
    };
    mem_ops.memory_generation = +[]() -> const std::uint64_t* {
        static const std::uint64_t gen = 2;
        return &gen;
    };
    BineHost::RegisterGuestMemory(&mem_ops);
    const u64 srt_va = reinterpret_cast<u64>(srt_buf.data());
    ProgramWitness srt_wit{};
    srt_wit.valid = true;
    srt_wit.ready_res_cacheable = true;
    srt_wit.ready_res_ud_mask = 0x0003u;
    srt_wit.ready_res_table_root_count = 1;
    srt_wit.ready_res_table_roots[0] = 0;
    srt_wit.ready_res_table_min_off[0] = 0;
    srt_wit.ready_res_table_end_off[0] = 32;
    {
        WitnessResource r{};
        r.kind = u8(Vulkan::ShaderV2::DescriptorKind::SampledImage);
        r.dwords = 8;
        r.usage = 1;
        r.table_mask = 0xFFu;
        r.bindless_kind = 1;
        r.ordinal = 0;
        r.expected_spec_key = 0x404u;
        for (u32 i = 0; i < 8; ++i) {
            r.source[i] = 0;
            r.table_offset[i] = i * 4u;
        }
        srt_wit.ready_resources.push_back(r);
    }
    const std::array<u32, 16> srt_ud{u32(srt_va), u32(srt_va >> 32)};
    const std::array<u32, 1> srt_spec{0x404u};
    const ResCache::ImageKey srt_key1{{40, 41, 42, 43, 44, 45, 46, 47}, 0x404u, 1, 1, false};
    rc_on.StoreImage(srt_key1, epoch, 20u, BbResources::ReadyValues::ImageWriteGen(20u), 444ull,
                     false, 8u);
    u64 srt_seq = 0;
    u32 srt_img = 0, srt_smp = 0;
    DrawResTags srt_tags{};
    HostRowIndices srt_host{};
    GVK::SetStageResReuseForTest(1);
    Check(GVK::RegisterStageResReuseForTest(srt_wit, srt_spec, srt_ud, 8u, rc_on, srt_seq,
                                            srt_img, srt_smp, &srt_tags, &srt_host) == 0 &&
              srt_seq == 444ull,
          "stage_reuse: SRT initial populate ok");

    // Mutate SRT memory + invalidate ChunkEpoch -> must miss StageResCache and pick up 555ull.
    srt_buf = {50, 51, 52, 53, 54, 55, 56, 57};
    BbMem::cpu_change_epoch.fetch_add(1, std::memory_order_release);
    const ResCache::ImageKey srt_key2{{50, 51, 52, 53, 54, 55, 56, 57}, 0x404u, 1, 1, false};
    rc_on.StoreImage(srt_key2, epoch, 21u, BbResources::ReadyValues::ImageWriteGen(21u), 555ull,
                     false, 9u);
    srt_seq = 0;
    srt_img = 0;
    srt_smp = 0;
    srt_tags.Clear();
    srt_host = HostRowIndices{};
    Check(GVK::RegisterStageResReuseForTest(srt_wit, srt_spec, srt_ud, 8u, rc_on, srt_seq,
                                            srt_img, srt_smp, &srt_tags, &srt_host) == 0 &&
              srt_seq == 555ull && srt_host.images[8] == 9u,
          "stage_reuse: SRT stamp invalidation forces StageResCache miss");

    GVK::SetStageResReuseForTest(-1);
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
    TestStageResReuse();
    TestVSharpPlan();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_hle_exact_gaps_and_stage_reuse\n");
    return 0;
}

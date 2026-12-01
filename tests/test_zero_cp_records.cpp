// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Unit tests for Zero-CP Step 2 (`zero_cp_records`): 32B POD layout, slab arena recycling,
// DCB sub-slice normalization, rollover hazard detection, and 1-to-1 PM4 stream verification.

#include "cp/zero_cp_records.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace BbCp;
using namespace BbCp::ZeroCp;

void Check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

constexpr u32 MakeType3(Op op, u32 body_words) {
    return (3u << 30) | ((body_words - 1u) << 16) | (u32(op) << 8);
}

void TestArenaPoolingAndMultiSlab() {
    DcbRecordArena arena{};
    DcbRecordSlab* s1 = arena.AcquireSlab();
    DcbRecordSlab* s2 = arena.AcquireSlab();
    Check(s1 != nullptr && s2 != nullptr && s1 != s2, "AcquireSlab allocates two distinct slabs");
    Check(arena.AllocatedSlabs() == 2u && arena.RecycledHits() == 0u, "allocated == 2");
    s1->used = 10;
    s2->used = 20;
    s1->next = s2;
    arena.ReleaseChain(s1);

    DcbRecordSlab* r1 = arena.AcquireSlab();
    DcbRecordSlab* r2 = arena.AcquireSlab();
    Check(r1 != nullptr && r2 != nullptr && r1->used == 0 && r2->used == 0,
          "recycled slabs reset used=0");
    Check(arena.AllocatedSlabs() == 2u && arena.RecycledHits() == 2u,
          "steady-state AcquireSlab reuses pooled slabs with 0 new allocations");
    r1->next = r2;
    arena.ReleaseChain(r1);
}

void TestEmitVerifyFullPm4Sequence() {
    SetRecordsModeForTest(RecordsMode::Verify);
    ResetRecordStateForTest();

    std::vector<u32> dcb(128, 2u << 30); // initialized with type-2 filler
    const u64 begin = reinterpret_cast<u64>(dcb.data());
    const u64 end = begin + dcb.size() * 4u;
    u32 cur = 0;

    // 1. SetContextReg (pure state -> ignored by non-draw verifier)
    dcb[cur + 0] = MakeType3(Op::SetContextReg, 2);
    dcb[cur + 1] = 0x008Eu;
    dcb[cur + 2] = 0xFu;
    cur += 3;

    // 2. WaitOnCeCounter (2 dwords)
    {
        DcbNonDrawRecord r{.kind = NonDrawKind::WaitOnCe, .pkt_dwords = 2, .hook_id = 0x10781D0u};
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 2u, r), "emit WaitOnCe");
        dcb[cur + 0] = MakeType3(Op::WaitOnCeCounter, 1);
        dcb[cur + 1] = 1u;
        cur += 2;
    }

    // 3. DispatchDirect (5 dwords + 2 NOP = 7 dwords)
    {
        DcbNonDrawRecord r{
            .kind = NonDrawKind::DispatchDirect,
            .pkt_dwords = 7,
            .a0 = u64(16u) | (u64(8u) << 32),
            .a1 = u64(2u) | (u64(1u) << 32),
            .a2 = 2u,
            .hook_id = 0x1074C50u,
        };
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 7u, r), "emit DispatchDirect");
        dcb[cur + 0] = MakeType3(Op::DispatchDirect, 4);
        dcb[cur + 1] = 16u;
        dcb[cur + 2] = 8u;
        dcb[cur + 3] = 2u;
        dcb[cur + 4] = 1u;
        dcb[cur + 5] = MakeType3(Op::Nop, 1);
        dcb[cur + 6] = 0u;
        cur += 7;
    }

    // 4. DmaData memory-to-memory copy (7 dwords)
    {
        const u64 src_va = 0x0000002233445500ull;
        const u64 dst_va = 0x0000006677889900ull;
        DcbNonDrawRecord r{
            .kind = NonDrawKind::DmaData,
            .pkt_dwords = 7,
            .flags = RecFlags::PackDma(0u, 0u, false),
            .a0 = dst_va,
            .a1 = src_va,
            .a2 = 4096u,
            .hook_id = 0x1073E60u,
        };
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 7u, r), "emit DmaData");
        dcb[cur + 0] = MakeType3(Op::DmaData, 6);
        dcb[cur + 1] = 0u; // dstSel=0 (Mem), srcSel=0 (Mem)
        dcb[cur + 2] = u32(src_va);
        dcb[cur + 3] = u32(src_va >> 32);
        dcb[cur + 4] = u32(dst_va);
        dcb[cur + 5] = u32(dst_va >> 32);
        dcb[cur + 6] = 4096u;
        cur += 7;
    }

    // 5. EventWriteEop Data64 + IrqAfterWrite (6 dwords)
    {
        const u64 eop_va = 0x0000001122334480ull;
        const u64 eop_val = 0xCAFEBABE12345678ull;
        DcbNonDrawRecord r{
            .kind = NonDrawKind::EventWriteEop,
            .pkt_dwords = 6,
            .flags = RecFlags::PackEop(2u /*Data64*/, 2u /*IrqAfterWrite*/),
            .a0 = eop_va,
            .a1 = eop_val,
            .a2 = 4u,
            .hook_id = 0x10778F0u,
        };
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 6u, r), "emit EventWriteEop");
        dcb[cur + 0] = MakeType3(Op::EventWriteEop, 5);
        dcb[cur + 1] = 0x500u | 4u;
        dcb[cur + 2] = u32(eop_va);
        dcb[cur + 3] = u32((eop_va >> 32) & 0xFFFFu) | (2u << 24) | (2u << 29);
        dcb[cur + 4] = u32(eop_val);
        dcb[cur + 5] = u32(eop_val >> 32);
        cur += 6;
    }

    // 6. WaitRegMem on memory (7 dwords)
    {
        const u64 wait_va = 0x0000001122334480ull;
        DcbNonDrawRecord r{
            .kind = NonDrawKind::WaitRegMem,
            .pkt_dwords = 7,
            .flags = RecFlags::PackWait(3u /*equal*/, true),
            .a0 = wait_va,
            .a1 = u64(0x12345678u) | (u64(0xFFFFFFFFu) << 32),
            .a2 = 10u,
            .hook_id = 0x1077B30u,
        };
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 7u, r), "emit WaitRegMem");
        dcb[cur + 0] = MakeType3(Op::WaitRegMem, 6);
        dcb[cur + 1] = 0x13u; // mem=1, func=3
        dcb[cur + 2] = u32(wait_va);
        dcb[cur + 3] = u32(wait_va >> 32);
        dcb[cur + 4] = 0x12345678u;
        dcb[cur + 5] = 0xFFFFFFFFu;
        dcb[cur + 6] = 10u;
        cur += 7;
    }

    // 7. IncrementDeCounter (2 dwords) + AcquireMem (7 dwords)
    {
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 2u,
                              {.kind = NonDrawKind::IncrementDe, .pkt_dwords = 2}),
              "emit IncrementDe");
        dcb[cur + 0] = MakeType3(Op::IncrementDeCounter, 1);
        dcb[cur + 1] = 0u;
        cur += 2;

        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 7u,
                              {.kind = NonDrawKind::AcquireMem, .pkt_dwords = 7}),
              "emit AcquireMem");
        dcb[cur + 0] = MakeType3(Op::AcquireMem, 6);
        dcb[cur + 1] = 0x28000000u;
        dcb[cur + 2] = 0x100u;
        dcb[cur + 3] = 0x2000u;
        dcb[cur + 4] = 0u;
        dcb[cur + 5] = 0u;
        dcb[cur + 6] = 10u;
        cur += 7;
    }

    std::vector<DcbNonDrawRecord> harvested;
    const bool clean = OnSubmitGfxRecords(begin, std::span<const u32>(dcb.data(), cur), harvested);
    Check(clean, "OnSubmitGfxRecords reported clean chunk (no rollover)");
    Check(harvested.size() == 7u, "harvested all 7 non-draw records");
    const ZeroCpRecordStats st = GetRecordStats();
    Check(st.records_matched == 7u && st.missing_hook_records == 0u &&
              st.extra_hook_records == 0u && st.field_mismatches == 0u,
          "1-to-1 PM4 verification matched 7/7 records with 0 mismatches");
}

void TestSubSliceNormalizationAndRolloverGuard() {
    SetRecordsModeForTest(RecordsMode::On);
    ResetRecordStateForTest();

    // Build a single 64-dword chunk submitted as two slices: [0..20) and [20..40)
    std::array<u32, 64> chunk{};
    const u64 begin = reinterpret_cast<u64>(chunk.data());
    const u64 end = begin + chunk.size() * 4u;

    // Record in slice 0 at dword 4, and in slice 1 at dword 26
    Check(EmitChunkRecord(begin, end, begin + 4u * 4u, 2u,
                          {.kind = NonDrawKind::WaitOnCe, .pkt_dwords = 2}),
          "slice0 record");
    Check(EmitChunkRecord(begin, end, begin + 26u * 4u, 2u,
                          {.kind = NonDrawKind::IncrementDe, .pkt_dwords = 2}),
          "slice1 record");

    std::vector<DcbNonDrawRecord> s0, s1;
    Check(TakeSubmittedRecords(begin, 20u, s0), "take slice 0");
    Check(s0.size() == 1u && s0[0].dcb_off == 4u && s0[0].kind == NonDrawKind::WaitOnCe,
          "slice 0 has WaitOnCe at off 4");

    Check(TakeSubmittedRecords(begin + 20u * 4u, 20u, s1), "take slice 1");
    Check(s1.size() == 1u && s1[0].dcb_off == 6u && s1[0].kind == NonDrawKind::IncrementDe,
          "slice 1 kept IncrementDe and normalized dcb_off from 26 to 6");

    // Rollover guard: 6-dword EOP at end - 8 bytes (only 2 dwords left) -> rejected & flagged
    const bool ok_roll = EmitChunkRecord(begin, end, end - 8u, 6u,
                                         {.kind = NonDrawKind::EventWriteEop, .pkt_dwords = 6});
    Check(!ok_roll, "rollover packet rejected from pre-rollover chunk");
    Check(GetRecordStats().rollover_skips == 1u, "rollover_skips == 1");
    std::vector<DcbNonDrawRecord> rolled;
    Check(!TakeSubmittedRecords(begin, 64u, rolled),
          "TakeSubmittedRecords reports rollover hazard=true (clean=false)");
}

void TestMismatchDetection() {
    SetRecordsModeForTest(RecordsMode::Verify);
    ResetRecordStateForTest();

    std::array<u32, 16> dcb{};
    dcb.fill(2u << 30);
    dcb[0] = MakeType3(Op::WaitOnCeCounter, 1);
    dcb[1] = 1u;
    dcb[2] = MakeType3(Op::IncrementDeCounter, 1);
    dcb[3] = 0u;

    // Only emit WaitOnCe hook -> IncrementDe at off 2 must be caught as missing_hook!
    std::vector<DcbNonDrawRecord> hooks{
        {.dcb_off = 0, .kind = NonDrawKind::WaitOnCe, .pkt_dwords = 2},
    };
    const VerifySummary sum = VerifyRecordsAgainstPm4(std::span<const u32>(dcb.data(), 4u), hooks);
    Check(!sum.exact && sum.matched == 1u && sum.missing_hook == 1u,
          "unhooked PM4 packet detected as missing_hook");
}

} // namespace

void TestPatchFlipReplacementAndAddressRecords() {
    SetRecordsModeForTest(RecordsMode::Verify);
    ResetRecordStateForTest();

    std::vector<u32> dcb(96, 2u << 30);
    const u64 begin = reinterpret_cast<u64>(dcb.data());
    const u64 end = begin + dcb.size() * 4u;
    u32 cur = 0;

    // 1. NID-imported DispatchDirect via EmitAddressRecord at offset 0 (5 dwords + 4 NOP = 9 dw)
    dcb[cur + 0] = MakeType3(Op::DispatchDirect, 4);
    dcb[cur + 1] = 8u;
    dcb[cur + 2] = 4u;
    dcb[cur + 3] = 1u;
    dcb[cur + 4] = 1u;
    EmitAddressRecord(begin + cur * 4u, DcbNonDrawRecord{
                                            .kind = NonDrawKind::DispatchDirect,
                                            .pkt_dwords = 5u,
                                            .a0 = u64(8u) | (u64(4u) << 32),
                                            .a1 = u64(1u) | (u64(1u) << 32),
                                            .a2 = 1u,
                                        });
    cur += 9;

    // 2. PrefetchIntoL2 noop DmaData targeting 0x3022C (7 dwords)
    {
        DcbNonDrawRecord r{
            .kind = NonDrawKind::DmaData,
            .pkt_dwords = 7u,
            .flags = RecFlags::PackDma(0u, 3u, true),
            .a0 = 0x3022Cu,
            .hook_id = 0x1073F50u,
        };
        Check(EmitChunkRecord(begin, end, begin + cur * 4u, 7u, r), "emit PrefetchIntoL2");
        dcb[cur + 0] = MakeType3(Op::DmaData, 6);
        dcb[cur + 1] = (3u << 29);
        dcb[cur + 2] = 0x40000000u;
        dcb[cur + 3] = 0u;
        dcb[cur + 4] = 0x3022Cu;
        dcb[cur + 5] = 0u;
        dcb[cur + 6] = 256u;
        cur += 7;
    }

    // 3. dcb.prepareFlip reserves 64 dwords at tail [32..96), then PatchFlip rewrites in-place:
    cur = 32;
    Check(EmitChunkRecord(begin, end, begin + cur * 4u, 64u,
                          {.kind = NonDrawKind::PrepareFlip, .pkt_dwords = 64u, .hook_id = 0x10784A0u}),
          "emit unpatched PrepareFlip");
    u32* pkt = dcb.data() + cur;
    const u64 vo_label = 0x0000000912340000ull;
    const u64 usr_label = 0x0000000956780000ull;
    // WriteData (5 dw) + Nop(PatchedFlip, body=0x34 -> 53 dw) + EventWriteEop (6 dw) = 64 dw
    pkt[0] = MakeType3(Op::WriteData, 4);
    pkt[1] = 0x500u;
    pkt[2] = u32(vo_label);
    pkt[3] = u32(vo_label >> 32);
    pkt[4] = 1u;
    pkt[5] = MakeType3(Op::Nop, 0x34u);
    pkt[6] = 0x68750776u;
    pkt[58] = MakeType3(Op::EventWriteEop, 5);
    pkt[59] = 0x504u;
    pkt[60] = u32(usr_label);
    pkt[61] = u32((usr_label >> 32) & 0xFFFFu) | 0x22000000u;
    pkt[62] = 0x77u;
    pkt[63] = 0u;
    ReplacePatchedFlipRecords(reinterpret_cast<u64>(pkt), pkt, 64u);

    std::vector<DcbNonDrawRecord> harvested;
    const bool clean = OnSubmitGfxRecords(begin, dcb, harvested);
    Check(clean, "patched flip chunk is clean");
    Check(harvested.size() == 5u, "harvested DispatchDirect + Prefetch + WriteData + Flip + Eop");
    const ZeroCpRecordStats st = GetRecordStats();
    Check(st.records_matched == 5u && st.missing_hook_records == 0u &&
              st.extra_hook_records == 0u && st.field_mismatches == 0u,
          "PatchFlip + EmitAddressRecord + PrefetchIntoL2 verify 5/5 with 0 mismatches");
}

void TestStage2ReleaseMemIndirectAndCcbHookRecords() {
    static_assert(sizeof(GnmHookRecord) == 32, "GnmHookRecord must be 32B POD");
    static_assert(sizeof(CcbHookRecord) == 32, "CcbHookRecord must be 32B POD");

    SetRecordsModeForTest(RecordsMode::Verify);
    ResetRecordStateForTest();

    // Part A: Compute ACB (`dispatch.*`) non-draw records (ReleaseMem, IndirectBufferCall,
    // MemSemaphore, EventWriteEos, and 4-dword MEC DispatchIndirect).
    std::vector<u32> acb(96, 2u << 30);
    const u64 acb_begin = reinterpret_cast<u64>(acb.data());
    const u64 acb_end = acb_begin + acb.size() * 4u;
    u32 cur = 0;

    // 1. MEC 4-dword DispatchIndirect (`sceGnmDispatchIndirectOnMec`)
    {
        const u64 args_va = 0x00000018ABCD0040ull;
        EmitAddressRecord(acb_begin + cur * 4u, GnmHookRecord{
                                                    .kind = NonDrawKind::DispatchIndirect,
                                                    .pkt_dwords = 4u,
                                                    .a0 = args_va,
                                                    .a1 = 1u,
                                                    .a2 = u32(args_va),
                                                });
        acb[cur + 0] = MakeType3(Op::DispatchIndirect, 3) | 2u;
        acb[cur + 1] = u32(args_va);
        acb[cur + 2] = u32(args_va >> 32);
        acb[cur + 3] = 1u;
        cur += 8;
    }

    // 2. ReleaseMem Data64 + Interrupt (`0x108B000`)
    {
        const u64 rel_va = 0x0000001234567800ull;
        const u64 rel_val = 0xDEADBEEFCAFE0001ull;
        Check(EmitChunkRecord(acb_begin, acb_end, acb_begin + cur * 4u, 7u,
                              GnmHookRecord{
                                  .kind = NonDrawKind::ReleaseMem,
                                  .pkt_dwords = 7u,
                                  .flags = RecFlags::PackEop(2u, 2u),
                                  .a0 = rel_va,
                                  .a1 = rel_val,
                                  .a2 = 0x14u,
                                  .hook_id = 0x108B000u,
                              }),
              "emit ReleaseMem Data64");
        acb[cur + 0] = MakeType3(Op::ReleaseMem, 6);
        acb[cur + 1] = 0x14u;
        acb[cur + 2] = (2u << 24) | (2u << 29);
        acb[cur + 3] = u32(rel_va);
        acb[cur + 4] = u32(rel_va >> 32);
        acb[cur + 5] = u32(rel_val);
        acb[cur + 6] = u32(rel_val >> 32);
        cur += 7;
    }

    // 3. EventWriteEos SignalFence (`0x108B8D0`, 5 dwords)
    {
        const u64 eos_va = 0x0000001234567900ull;
        Check(EmitChunkRecord(acb_begin, acb_end, acb_begin + cur * 4u, 5u,
                              GnmHookRecord{
                                  .kind = NonDrawKind::EventWriteEos,
                                  .pkt_dwords = 5u,
                                  .flags = 2u,
                                  .a0 = eos_va,
                                  .a1 = 0x7788u,
                                  .a2 = 0x2Fu,
                                  .hook_id = 0x108B8D0u,
                              }),
              "emit EventWriteEos");
        acb[cur + 0] = MakeType3(Op::EventWriteEos, 4);
        acb[cur + 1] = 0x52Fu;
        acb[cur + 2] = u32(eos_va);
        acb[cur + 3] = u32((eos_va >> 32) & 0xFFFFu) | (2u << 29);
        acb[cur + 4] = 0x7788u;
        cur += 5;
    }

    // 4. MemSemaphore signal + wait (`0x108B9F0` & `0x108BA70`)
    {
        const u64 sem_va = 0x0000001234567A00ull;
        Check(EmitChunkRecord(acb_begin, acb_end, acb_begin + cur * 4u, 3u,
                              GnmHookRecord{
                                  .kind = NonDrawKind::MemSemaphore,
                                  .pkt_dwords = 3u,
                                  .flags = 6u | (1u << 4),
                                  .a0 = sem_va,
                                  .hook_id = 0x108B9F0u,
                              }),
              "emit MemSemaphore signal");
        acb[cur + 0] = MakeType3(Op::MemSemaphore, 2);
        acb[cur + 1] = u32(sem_va);
        acb[cur + 2] = u32((sem_va >> 32) & 0xFFu) | (1u << 20) | (6u << 29);
        cur += 3;

        Check(EmitChunkRecord(acb_begin, acb_end, acb_begin + cur * 4u, 3u,
                              GnmHookRecord{
                                  .kind = NonDrawKind::MemSemaphore,
                                  .pkt_dwords = 3u,
                                  .flags = 7u,
                                  .a0 = sem_va,
                                  .hook_id = 0x108BA70u,
                              }),
              "emit MemSemaphore wait");
        acb[cur + 0] = MakeType3(Op::MemSemaphore, 2);
        acb[cur + 1] = u32(sem_va);
        acb[cur + 2] = u32((sem_va >> 32) & 0xFFu) | (7u << 29);
        cur += 3;
    }

    // 5. IndirectBufferCall (`dispatch.callCommandBuffer?` + `dispatch.chainCommandBuffer`)
    {
        const u64 ib_va = 0x0000001900001000ull;
        Check(EmitChunkRecord(acb_begin, acb_end, acb_begin + cur * 4u, 4u,
                              GnmHookRecord{
                                  .kind = NonDrawKind::IndirectBufferCall,
                                  .pkt_dwords = 4u,
                                  .flags = 0u,
                                  .a0 = ib_va,
                                  .a2 = 64u,
                                  .hook_id = 0x108B330u,
                              }),
              "emit IndirectBuffer call");
        acb[cur + 0] = MakeType3(Op::IndirectBuffer, 3);
        acb[cur + 1] = u32(ib_va);
        acb[cur + 2] = u32((ib_va >> 32) & 0xFFFFu);
        acb[cur + 3] = 64u;
        cur += 4;

        Check(EmitChunkRecord(acb_begin, acb_end, acb_begin + cur * 4u, 4u,
                              GnmHookRecord{
                                  .kind = NonDrawKind::IndirectBufferCall,
                                  .pkt_dwords = 4u,
                                  .flags = 1u,
                                  .a0 = ib_va + 256u,
                                  .a2 = 32u,
                                  .hook_id = 0x108B3B0u,
                              }),
              "emit IndirectBuffer chain");
        acb[cur + 0] = MakeType3(Op::IndirectBuffer, 3);
        acb[cur + 1] = u32(ib_va + 256u);
        acb[cur + 2] = u32(((ib_va + 256u) >> 32) & 0xFFFFu);
        acb[cur + 3] = 32u | (1u << 20);
        cur += 4;
    }

    std::vector<DcbNonDrawRecord> acb_harvested;
    Check(OnSubmitGfxRecords(acb_begin, std::span<const u32>(acb.data(), cur), acb_harvested),
          "ACB OnSubmitGfxRecords clean");
    Check(acb_harvested.size() == 7u, "harvested all 7 Stage 2 ACB records");

    // Part B: ConstantCommandBuffer (`ccb.*`) hook records & 1-to-1 PM4 verifier.
    std::vector<u32> ccb(64, 2u << 30);
    const u64 ccb_begin = reinterpret_cast<u64>(ccb.data());
    const u64 ccb_end = ccb_begin + ccb.size() * 4u;
    u32 cc = 0;

    // 1. writeToCpRam (`0x11fd320`, 2 payload dwords)
    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 4u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::WriteConstRam,
                                 .pkt_dwords = 4u,
                                 .flags = 0u,
                                 .a0 = u64(0xAABBCCDDu) | (u64(0x11223344u) << 32),
                                 .a1 = 0x100u,
                                 .a2 = 2u,
                                 .hook_id = 0x11FD320u,
                             }),
          "emit ccb WriteConstRam");
    ccb[cc + 0] = MakeType3(Op::WriteConstRam, 3);
    ccb[cc + 1] = 0x100u;
    ccb[cc + 2] = 0xAABBCCDDu;
    ccb[cc + 3] = 0x11223344u;
    cc += 4;

    // 2. allocateCpRamWrite (`0x11fd3e0`, inline payload written after hook)
    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 5u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::WriteConstRam,
                                 .pkt_dwords = 5u,
                                 .flags = 1u,
                                 .a0 = 0ull,
                                 .a1 = 0x200u,
                                 .a2 = 3u,
                                 .hook_id = 0x11FD3E0u,
                             }),
          "emit ccb allocateCpRamWrite");
    ccb[cc + 0] = MakeType3(Op::WriteConstRam, 4);
    ccb[cc + 1] = 0x200u;
    ccb[cc + 2] = 0x99887766u;
    ccb[cc + 3] = 0x55443322u;
    ccb[cc + 4] = 0xCAFEBABEu;
    cc += 5;

    // 3. cpRamDump (`0x11fd280`, 5 dwords)
    const u64 dump_va = 0x0000000844556600ull;
    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 5u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::DumpConstRam,
                                 .pkt_dwords = 5u,
                                 .a0 = dump_va,
                                 .a1 = 0x100u,
                                 .a2 = 5u,
                                 .hook_id = 0x11FD280u,
                             }),
          "emit ccb DumpConstRam");
    ccb[cc + 0] = MakeType3(Op::DumpConstRam, 4);
    ccb[cc + 1] = 0x100u;
    ccb[cc + 2] = 5u;
    ccb[cc + 3] = u32(dump_va);
    ccb[cc + 4] = u32(dump_va >> 32);
    cc += 5;

    // 4. incrementCeCounter (`0x11fd190`, inc=1) + (`0x11fd1e0`, inc=3) + waitOnDeCounterDiff (`0x11fd230`) + callCommandBuffer (`0x11fd850`)
    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 2u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::IncrementCeCounter,
                                 .pkt_dwords = 2u,
                                 .a2 = 1u,
                                 .hook_id = 0x11FD190u,
                             }),
          "emit ccb IncrementCeCounter(1)");
    ccb[cc + 0] = MakeType3(Op::IncrementCeCounter, 1);
    ccb[cc + 1] = 1u;
    cc += 2;

    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 2u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::IncrementCeCounter,
                                 .pkt_dwords = 2u,
                                 .a2 = 3u,
                                 .hook_id = 0x11FD1E0u,
                             }),
          "emit ccb IncrementCeCounterForDispatchDraw(3)");
    ccb[cc + 0] = MakeType3(Op::IncrementCeCounter, 1);
    ccb[cc + 1] = 3u;
    cc += 2;

    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 2u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::WaitOnDeCounterDiff,
                                 .pkt_dwords = 2u,
                                 .a2 = 4u,
                                 .hook_id = 0x11FD230u,
                             }),
          "emit ccb WaitOnDeCounterDiff");
    ccb[cc + 0] = MakeType3(Op::WaitOnDeCounterDiff, 1);
    ccb[cc + 1] = 4u;
    cc += 2;

    const u64 ib_const_va = 0x0000000899001000ull;
    Check(EmitCcbChunkRecord(ccb_begin, ccb_end, ccb_begin + cc * 4u, 4u,
                             CcbHookRecord{
                                 .kind = CcbOpKind::IndirectBufferConst,
                                 .pkt_dwords = 4u,
                                 .a0 = ib_const_va,
                                 .a2 = 16u,
                                 .hook_id = 0x11FD850u,
                             }),
          "emit ccb IndirectBufferConst");
    ccb[cc + 0] = MakeType3(Op::IndirectBufferConst, 3);
    ccb[cc + 1] = u32(ib_const_va);
    ccb[cc + 2] = u32(ib_const_va >> 32);
    ccb[cc + 3] = 16u;
    cc += 4;

    std::vector<CcbHookRecord> ccb_harvested;
    Check(OnSubmitGfxCcbRecords(ccb_begin, std::span<const u32>(ccb.data(), cc), ccb_harvested),
          "CCB OnSubmitGfxCcbRecords clean");
    Check(ccb_harvested.size() == 7u, "harvested all 7 CCB records");

    const ZeroCpRecordStats st = GetRecordStats();
    Check(st.records_matched == 7u && st.missing_hook_records == 0u &&
              st.extra_hook_records == 0u && st.field_mismatches == 0u,
          "ACB Stage 2 records matched 7/7 with 0 mismatches");
    Check(st.ccb_records_matched == 7u && st.ccb_mismatches == 0u,
          "CCB Stage 2 records matched 7/7 with 0 mismatches");
}

void TestPostAuditDispatchPredicationAndShadowSettle() {
    SetRecordsModeForTest(RecordsMode::Verify);
    ResetRecordStateForTest();

    alignas(16) std::array<u32, 32> dcb{};
    dcb.fill(2u << 30);
    const u64 base = reinterpret_cast<u64>(dcb.data());
    u32 cur = 0;

    // Predicated DispatchDirect (header bit 0 = 1)
    EmitAddressRecord(base + cur * 4u, DcbNonDrawRecord{
                                           .kind = NonDrawKind::DispatchDirect,
                                           .pkt_dwords = 5u,
                                           .flags = RecFlags::PackDispatch(true),
                                           .a0 = u64(8u) | (u64(4u) << 32),
                                           .a1 = u64(2u) | (1ull << 32),
                                           .a2 = 2u,
                                           .hook_id = 0u,
                                       });
    dcb[cur + 0] = MakeType3(Op::DispatchDirect, 4) | 1u;
    dcb[cur + 1] = 8u;
    dcb[cur + 2] = 4u;
    dcb[cur + 3] = 2u;
    dcb[cur + 4] = 1u;
    cur += 5;

    // Predicated DispatchIndirect (header bit 0 = 1)
    EmitAddressRecord(base + cur * 4u, DcbNonDrawRecord{
                                           .kind = NonDrawKind::DispatchIndirect,
                                           .pkt_dwords = 3u,
                                           .flags = RecFlags::PackDispatch(true),
                                           .a1 = 1u,
                                           .a2 = 0x40u,
                                           .hook_id = 0u,
                                       });
    dcb[cur + 0] = MakeType3(Op::DispatchIndirect, 2) | 1u;
    dcb[cur + 1] = 0x40u;
    dcb[cur + 2] = 1u;
    cur += 3;

    std::vector<DcbNonDrawRecord> harvested;
    Check(OnSubmitGfxRecords(base, std::span<const u32>(dcb.data(), cur), harvested),
          "predicated Dispatch OnSubmitGfxRecords clean");
    Check(harvested.size() == 2u && GetRecordStats().field_mismatches == 0u,
          "predicated DispatchDirect + DispatchIndirect matched 2/2");

    // Flipping predication bit on hook_id == 0 record must flag a mismatch:
    harvested[0].flags = RecFlags::PackDispatch(false);
    const VerifySummary mis = VerifyRecordsAgainstPm4(std::span<const u32>(dcb.data(), cur), harvested);
    Check(!mis.exact && mis.field_mismatches == 1u,
          "predication mismatch on imported sceGnmDispatchDirect detected");

    // Verify O(draws) shadow draw settle helper:
    static std::vector<u64> consumed;
    consumed.clear();
    auto consume_cb = +[](u64 addr) noexcept -> bool {
        consumed.push_back(addr);
        return true;
    };
    const std::array<u64, 3> addrs{0x800100ull, 0x800140ull, 0x800180ull};
    PublishSubmitShadowDraws(addrs, consume_cb);
    SettlePublishedShadowDraws(false); // fallback: must NOT consume early
    Check(consumed.empty(), "SettlePublishedShadowDraws(false) preserves table for ObserveSubmission");

    PublishSubmitShadowDraws(addrs, consume_cb);
    SettlePublishedShadowDraws(true); // skipped shadow: consumes all 3 in O(draws)
    Check(consumed.size() == 3u && consumed[0] == 0x800100ull && consumed[2] == 0x800180ull,
          "SettlePublishedShadowDraws(true) consumes all published span draws");
}

int main() {
    TestArenaPoolingAndMultiSlab();
    TestEmitVerifyFullPm4Sequence();
    TestSubSliceNormalizationAndRolloverGuard();
    TestMismatchDetection();
    TestPatchFlipReplacementAndAddressRecords();
    TestStage2ReleaseMemIndirectAndCcbHookRecords();
    TestPostAuditDispatchPredicationAndShadowSettle();
    std::printf("PASS: zero-cp-records-test\n");
    return 0;
}

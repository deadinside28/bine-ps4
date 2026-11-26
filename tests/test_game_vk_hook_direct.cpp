// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Unit tests for R2 (game_vk_hook_direct): direct DcbStream shadow/known/version/delta updates
// from libGnm hook arguments, automatic PM4 gap-fallback, rollover guard, and verify comparison.

#include "cp/command_processor.h"
#include "cp/cp_pm4.h"
#include "render/game_vk_hook_direct.h"
#include "render/game_vk_stream.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using namespace Vulkan::GameVkDirect;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

u32 MakeType3(BbCp::Op op, u32 body_words) {
    return (3u << 30) | ((body_words - 1u) << 16) | (u32(op) << 8);
}

void ApplyPm4Ref(DcbStream& ref, const u32* pkt, u32 body_words) {
    u64 checksum = 0;
    BbCp::CommandProcessor::ApplyGraphicsRegisterPacket(ref.shadow, pkt, checksum, nullptr,
                                                        nullptr, false, 0);
    const BbCp::Op op = BbCp::Header{pkt[0]}.Opcode();
    const u32* body = pkt + 1;
    if (op == BbCp::Op::SetContextReg) {
        ref.MarkKnown(BbCp::Bank::Context + (body[0] & 0xFFFFu), body_words - 1u);
    } else if (op == BbCp::Op::SetUconfigReg) {
        ref.MarkKnown(BbCp::Bank::Uconfig + (body[0] & 0xFFFFu), body_words - 1u);
    } else if (op == BbCp::Op::SetShReg && (body[0] & 0xFFFFu) < 0x200u) {
        ref.MarkKnown(BbCp::Bank::Sh + (body[0] & 0xFFFFu), body_words - 1u);
    }
}

void TestDirectSettersAndVersions() {
    ResetHookDirectCountersForTest();
    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    std::array<u32, 256> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4;
    u64 cursor = begin;

    // 1. setRenderTargetMask (static reg 0xA08E)
    HookDirectWriteReg(hd, begin, end, cursor, 12u, 0xA08Eu, 0xFu, &ref, 1);
    cursor += 12u;
    Check(hd.Has(0xA08Eu) && hd.shadow.reg_array[0xA08Eu] == 0xFu, "setRenderTargetMask shadow");
    Check(hd.static_regs_version >= 1u && hd.seed_version >= 1u, "static reg bumped versions");
    Check(hd.expected_next_cmdptr == cursor, "expected_next advanced by 12");

    // 2. setBlendControl (static reg 0xA1E0)
    const u64 prev_static = hd.static_regs_version;
    HookDirectWriteReg(hd, begin, end, cursor, 12u, 0xA1E0u, 0x12340001u, &ref, 2);
    cursor += 12u;
    Check(hd.shadow.reg_array[0xA1E0u] == 0x12340001u, "setBlendControl shadow");
    Check(hd.static_regs_version > prev_static, "blendControl bumped static_regs_version");

    // 3. setDepthStencilControl (dynamic reg 0xA200)
    const u64 prev_dyn = hd.dynamic_version;
    const u64 prev_static2 = hd.static_regs_version;
    HookDirectWriteReg(hd, begin, end, cursor, 12u, 0xA200u, 0x00000007u, &ref, 3);
    cursor += 12u;
    Check(hd.shadow.reg_array[0xA200u] == 0x00000007u, "setDepthStencilControl shadow");
    Check(hd.dynamic_version > prev_dyn, "depthStencilControl bumped dynamic_version");
    Check(hd.static_regs_version == prev_static2, "depthStencilControl did not bump static");

    // 4. setVsShader + modifier
    std::array<u32, 7> vs_regs{0x80001000u, 0u, 0x00000040u, 0x00000080u, 0x11u, 0x22u, 0x33u};
    HookDirectSetVsShader(hd, begin, end, cursor, vs_regs.data(), 0x00000100u, false, &ref);
    cursor += 29u * 4u;
    Check(hd.shadow.reg_array[0x2C48u] == 0x80001000u, "VS PGM_LO");
    Check(hd.shadow.reg_array[0x2C4Au] == ((0x40u & 0xFCFFFC3Fu) | 0x100u), "VS RSRC1 modifier");
    Check(hd.shadow.reg_array[0xA207u] == 0x33u, "PA_CL_VS_OUT_CNTL");
    Check(hd.shadow.reg_array[0xA1B1u] == 0x11u, "SPI_VS_OUT_CONFIG");
    Check(hd.shadow.reg_array[0xA1C3u] == 0x22u, "SPI_SHADER_POS_FORMAT");

    // 5. setPsShader350 (valid + null)
    std::array<u32, 12> ps_regs{0x80002000u, 0u, 0x1u, 0x2u, 0x3u, 0x4u,
                                0x5u, 0x6u, 0x7u, 0x8u, 0x9u, 0xFu};
    HookDirectSetPsShader(hd, begin, end, cursor, ps_regs.data(), false, true, 160u, &ref);
    cursor += 160u;
    Check(hd.shadow.reg_array[0x2C08u] == 0x80002000u, "PS PGM_LO");
    Check(hd.shadow.reg_array[0xA08Fu] == 0xFu, "PS CB_SHADER_MASK");
    HookDirectSetPsShader(hd, begin, end, cursor, nullptr, false, true, 160u, &ref);
    cursor += 160u;
    Check(hd.shadow.reg_array[0x2C08u] == 0u && hd.shadow.reg_array[0xA203u] == 0u,
          "PS null clears PGM_LO and DB_SHADER_CONTROL");

    // 6. UserData (PS stage=1, VS stage=2, CS stage=0 ignored)
    const std::array<u32, 4> vsharp{0xAAAA0001u, 0xBBBB0002u, 0xCCCC0003u, 0xDDDD0004u};
    HookDirectWriteUserData(hd, begin, end, cursor, 32u, 2u, 4u, 4u, vsharp.data(), &ref, 4);
    cursor += 32u;
    Check(hd.shadow.reg_array[0x2C4Cu + 4u] == 0xAAAA0001u, "VS user_data[4]");
    Check(hd.shadow.reg_array[0x2C4Cu + 7u] == 0xDDDD0004u, "VS user_data[7]");

    // CS stage (0) must not touch graphics SH regs
    HookDirectWriteUserData(hd, begin, end, cursor, 32u, 0u, 0u, 4u, vsharp.data(), &ref, 5);
    cursor += 32u;
    Check(!hd.Has(0x2C0Cu), "CS stage did not write PS user_data");

    // 7. IndexBuffer, IndexSize, NumInstances, Viewport, Predication
    HookDirectSetIndexBuffer(hd, begin, end, cursor, 0x0000001234567890ull, &ref);
    cursor += 12u;
    Check(hd.shadow.index_base_address.Address<u64>() == 0x0000001234567890ull, "IndexBuffer");
    Check(hd.delta.pending_has_index_base &&
              hd.delta.pending_index_base == 0x0000001234567890ull,
          "Delta NoteIndexBase");

    HookDirectSetIndexSize(hd, begin, end, cursor, 1u, &ref);
    cursor += 8u;
    Check(hd.shadow.reg_array[BbCp::Reg::VgtDmaIndexType] == 1u, "IndexSize");
    Check(hd.delta.pending_has_index_type && hd.delta.pending_index_type == 1u,
          "Delta NoteIndexType");

    HookDirectSetNumInstances(hd, begin, end, cursor, 4u, &ref);
    cursor += 8u;
    Check(hd.shadow.reg_array[BbCp::Reg::VgtNumInstances] == 4u, "NumInstances");
    Check(hd.delta.pending_has_num_instances && hd.delta.pending_num_instances == 4u,
          "Delta NoteNumInstances");

    const std::array<u32, 3> scale{0x3F800000u, 0x40000000u, 0x3F000000u};
    const std::array<u32, 3> offset{0x44000000u, 0x43800000u, 0x3F000000u};
    HookDirectSetViewport(hd, begin, end, cursor, 0u, 0u, 0x3F800000u, scale.data(), offset.data(),
                          &ref);
    cursor += 48u;
    Check(hd.shadow.reg_array[0xA0B4u] == 0u && hd.shadow.reg_array[0xA0B5u] == 0x3F800000u,
          "Viewport zmin/zmax");
    Check(hd.shadow.reg_array[0xA10Fu] == 0x3F800000u && hd.shadow.reg_array[0xA110u] == 0x44000000u,
          "Viewport scale/offset");

    HookDirectSetPredication(hd, begin, end, cursor, 1u, &ref);
    cursor += 12u;
    Check(hd.predicated, "SetPredication sets predicated");
    HookDirectSetPredication(hd, begin, end, cursor, 0u, &ref);
    cursor += 12u;
    Check(!hd.predicated, "SetPredication(0) clears predicated");
}

void TestGapFallbackAndVerify() {
    ResetHookDirectCountersForTest();
    std::array<u32, 128> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4;

    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};

    // Packet 0 at offset 0 (3 dwords): hooked SetContextReg(0xA08E = 0xF)
    dcb_buf[0] = MakeType3(BbCp::Op::SetContextReg, 2);
    dcb_buf[1] = 0xA08Eu - BbCp::Bank::Context;
    dcb_buf[2] = 0xFu;
    HookDirectWriteReg(hd, begin, end, begin, 12u, 0xA08Eu, 0xFu, &ref, 1);
    ApplyPm4Ref(ref, &dcb_buf[0], 2);

    // Packet 1 at offset 3 (3 dwords): UNHOOKED inline SetContextReg(0xA200 = 0x7) -> gap!
    dcb_buf[3] = MakeType3(BbCp::Op::SetContextReg, 2);
    dcb_buf[4] = 0xA200u - BbCp::Bank::Context;
    dcb_buf[5] = 0x7u;
    ApplyPm4Ref(ref, &dcb_buf[3], 2);

    // Draw at offset 6: VerifyHookDirectAgainstStream should gap-walk packet 1 and match 100%
    const u64 draw_cmdptr = begin + 6u * 4u;
    const bool ok1 = VerifyHookDirectAgainstStream(hd, ref, begin, end, draw_cmdptr, true);
    Check(ok1, "gap-fallback verify matched");
    const HookDirectStats st1 = GetHookDirectStats();
    Check(st1.fallback_draws == 1u && st1.direct_draws == 0u, "gap counted as fallback_draw");
    Check(st1.gap_bytes == 12u && st1.gap_packets == 1u, "gap_bytes == 12, gap_packets == 1");
    Check(st1.verify_mismatches == 0u, "0 mismatches after gap-fallback");

    // Packet 2 at offset 6 (3 dwords): hooked SetPrimitiveType(0xC242 = 4)
    dcb_buf[6] = MakeType3(BbCp::Op::SetUconfigReg, 2);
    dcb_buf[7] = 0xC242u - BbCp::Bank::Uconfig;
    dcb_buf[8] = 4u;
    HookDirectWriteReg(hd, begin, end, draw_cmdptr, 12u, 0xC242u, 4u, &ref, 2);
    ApplyPm4Ref(ref, &dcb_buf[6], 2);

    // Draw at offset 9: exact hit (0 gap)!
    const u64 draw2_cmdptr = begin + 9u * 4u;
    const bool ok2 = VerifyHookDirectAgainstStream(hd, ref, begin, end, draw2_cmdptr, true);
    Check(ok2, "direct draw verify matched");
    const HookDirectStats st2 = GetHookDirectStats();
    Check(st2.direct_draws == 1u && st2.fallback_draws == 1u, "direct_draws == 1");
    Check(st2.verify_mismatches == 0u, "still 0 mismatches");

    // Verify mismatch detection: corrupt hd.shadow and verify it catches and reports
    hd.shadow.reg_array[0xA08Eu] = 0xDEADu;
    const bool ok3 = VerifyHookDirectAgainstStream(hd, ref, begin, end, draw2_cmdptr, false);
    Check(!ok3, "mismatch detected");
    const HookDirectStats st3 = GetHookDirectStats();
    Check(st3.verify_mismatches == 1u && st3.verify_field_mismatches >= 1u,
          "mismatch counters incremented");

    // Rollover guard: cmdptr + 12 > end -> expected_next_cmdptr becomes 0
    HookDirectWriteReg(hd, begin, end, end - 4u, 12u, 0xA08Eu, 0x3u, &ref, 3);
    Check(hd.expected_next_cmdptr == 0u, "rollover guard clears expected_next_cmdptr");
}

void TestRenderAndDepthTargets() {
    ResetHookDirectCountersForTest();
    std::array<u32, 128> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4u;
    HookDirectStream hd{};
    DcbStream ref{};
    ref.shadow.SetDefaults();
    ref.walk_begin = begin;
    ref.walk_end = end;
    ref.walk_cursor = begin;

    // 1. Null render target on slot 1: 12 bytes, clears CB_COLOR1_INFO (0xA318 + 15 + 4)
    u64 cursor = begin;
    HookDirectSetRenderTarget(hd, begin, end, cursor, 1u, nullptr, 0x02000071u, &ref);
    Check(hd.expected_next_cmdptr == cursor + 12u, "null RT advances 12B");
    Check(hd.Has(0xA318u + 15u + 4u) && hd.shadow.reg_array[0xA318u + 15u + 4u] == 0u,
          "null RT clears INFO");

    // 2. Non-null render target on slot 0 (SDK 2.00): 60 bytes, writes 11 regs
    cursor = hd.expected_next_cmdptr;
    std::array<u32, 16> rt{};
    for (u32 i = 0; i < 11u; ++i) {
        rt[i] = 0x1000u + i;
    }
    HookDirectSetRenderTarget(hd, begin, end, cursor, 0u, rt.data(), 0x02000071u, &ref);
    Check(hd.expected_next_cmdptr == cursor + 60u, "non-null RT SDK2 advances 60B");
    for (u32 i = 0; i < 11u; ++i) {
        Check(hd.Has(0xA318u + i) && hd.shadow.reg_array[0xA318u + i] == 0x1000u + i,
              "non-null RT reg matches");
    }

    // 3. Unknown/SDK4 non-null RT (including base256 == 0) falls back safely
    cursor = hd.expected_next_cmdptr;
    HookDirectSetRenderTarget(hd, begin, end, cursor, 0u, rt.data(), 0x04008061u, &ref);
    Check(hd.expected_next_cmdptr == cursor, "SDK4 RT leaves cursor for gap-fallback");
    std::array<u32, 16> rt_zero_base{};
    rt_zero_base[4] = 0x00008004u;
    HookDirectSetRenderTarget(hd, begin, end, cursor, 0u, rt_zero_base.data(), 0x04008061u, &ref);
    Check(hd.expected_next_cmdptr == cursor,
          "SDK4 non-null RT with base256==0 leaves cursor for gap-fallback");

    // 4. Null depth target: 24 bytes, clears DB_Z_INFO/DB_STENCIL_INFO
    HookDirectSetDepthRenderTarget(hd, begin, end, cursor, nullptr, &ref);
    Check(hd.expected_next_cmdptr == cursor + 24u, "null depth RT advances 24B");
    Check(hd.shadow.reg_array[0xA010u] == 0u && hd.shadow.reg_array[0xA011u] == 0u,
          "null depth RT clears Z/Stencil info");

    // 5. Present depth target: 96 bytes
    cursor = hd.expected_next_cmdptr;
    std::array<u32, 16> db{};
    db[3] = 0x55550000u; // non-zero Z address -> present
    db[8] = 0x80001000u;
    db[9] = 0x90001000u;
    db[10] = 0xA0001000u;
    db[11] = 0xB0001000u;
    HookDirectSetDepthRenderTarget(hd, begin, end, cursor, db.data(), &ref);
    Check(hd.expected_next_cmdptr == cursor + 96u, "present depth RT advances 96B");
    Check(hd.shadow.reg_array[0xA013u] == 0x55550000u &&
              hd.shadow.reg_array[0xA002u] == 0x80001000u &&
              hd.shadow.reg_array[0xA005u] == 0x90001000u &&
              hd.shadow.reg_array[0xA2AFu] == 0xA0001000u &&
              hd.shadow.reg_array[0xA00Fu] == 0xB0001000u,
          "present depth RT regs match");
}

void TestResetCursorAndMixedGapSync() {
    ResetHookDirectCountersForTest();
    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    std::array<u32, 64> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4;

    // Packet 0 at offset 0 (3 dwords): SetContextReg 0xA00D = 0x00020002 (2x2 scissor)
    dcb_buf[0] = MakeType3(BbCp::Op::SetContextReg, 2);
    dcb_buf[1] = 0xA00Du - BbCp::Bank::Context;
    dcb_buf[2] = 0x00020002u;
    ApplyPm4Ref(ref, &dcb_buf[0], 2);

    // Packet 1 at offset 3 (3 dwords): SetContextReg 0xA00D = 0x00400040 (64x64 scissor)
    dcb_buf[3] = MakeType3(BbCp::Op::SetContextReg, 2);
    dcb_buf[4] = 0xA00Du - BbCp::Bank::Context;
    dcb_buf[5] = 0x00400040u;

    // Simulate ref already walked to offset 6 (cmdptr_mid) with 0x00400040
    const u64 cmdptr_mid = begin + 6u * 4u;
    ApplyPm4Ref(ref, &dcb_buf[3], 2);
    ref.walk_begin = begin;
    ref.walk_end = end;
    ref.walk_cursor = cmdptr_mid;

    // ResetHookDirectFromStream must set expected_next_cmdptr = ref.walk_cursor (cmdptr_mid),
    // NOT beginptr; otherwise a subsequent hook at cmdptr_mid would re-walk [begin, cmdptr_mid).
    ResetHookDirectFromStream(hd, ref, begin, end, cmdptr_mid);
    Check(hd.expected_next_cmdptr == cmdptr_mid,
          "ResetHookDirectFromStream preserves ref.walk_cursor");

    // Now overwrite offset 0..2 with an unhooked gap packet (0xA082 = 0x00400040) after cmdptr_mid
    // and place a hooked SetContextReg at offset 6 (3 dwords): 0xA08E = 0xF.
    dcb_buf[6] = MakeType3(BbCp::Op::SetContextReg, 2);
    dcb_buf[7] = 0xA08Eu - BbCp::Bank::Context;
    dcb_buf[8] = 0x0000000Fu;
    // Also place an unhooked DrawIndexAuto at offset 9 (3 dwords) as a gap before offset 12
    dcb_buf[9] = MakeType3(BbCp::Op::DrawIndexAuto, 2);
    dcb_buf[10] = 36u;
    dcb_buf[11] = 2u;

    HookDirectWriteReg(hd, begin, end, cmdptr_mid, 12u, 0xA08Eu, 0xFu, &ref, 1);
    ApplyPm4Ref(ref, &dcb_buf[6], 2);
    ApplyPm4Ref(ref, &dcb_buf[9], 2);
    ref.MarkKnown(BbCp::Reg::VgtNumIndices, 1);
    ref.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1);

    const u64 cmdptr_after_draw = begin + 12u * 4u;
    ref.walk_cursor = cmdptr_after_draw;
    const bool ok = VerifyHookDirectAgainstStream(hd, ref, begin, end, cmdptr_after_draw, true);
    Check(ok, "mixed hook + unhooked DrawIndexAuto gap verifies with 0 mismatches");
}

void TestChunkRolloverSync() {
    std::vector<u32> chunk1(64, 0);
    std::vector<u32> chunk2(64, 0);
    const u64 b1 = reinterpret_cast<u64>(chunk1.data());
    const u64 e1 = b1 + chunk1.size() * 4;
    const u64 b2 = reinterpret_cast<u64>(chunk2.data());
    const u64 e2 = b2 + chunk2.size() * 4;

    // chunk2 starts with an unhooked SetShReg PS user_data[0..1] (0x2C0C..0x2C0D) at b2,
    // followed by an observed write at b2 + 16.
    chunk2[0] = MakeType3(BbCp::Op::SetShReg, 3); // 4 dwords = 16 bytes
    chunk2[1] = 0x2C0Cu - BbCp::Bank::Sh;
    chunk2[2] = 0x11223344u;
    chunk2[3] = 0x55667788u;

    HookDirectStream hd{};
    DcbStream ref{};
    ref.shadow.SetDefaults();
    ref.known.fill(0);
    ref.walk_begin = b1;
    ref.walk_end = e1;
    ref.walk_cursor = b1;

    HookDirectWriteReg(hd, b1, e1, b1, 12, 0xA000u, 0x1u, &ref, 1);
    // Simulate rollover at end of chunk1: expected_next_cmdptr becomes 0.
    HookDirectWriteReg(hd, b1, e1, e1 - 4, 12, 0xA000u, 0x2u, &ref, 2);
    Check(hd.expected_next_cmdptr == 0, "rollover clears expected_next_cmdptr");

    // Next hook lands in chunk2 at b2 + 16; SyncHookDirectTo must walk [b2, b2 + 16).
    HookDirectWriteReg(hd, b2, e2, b2 + 16, 12, 0xA000u, 0x3u, &ref, 3);
    Check(hd.Has(0x2C0Cu) && hd.shadow.reg_array[0x2C0Cu] == 0x11223344u,
          "rollover sync walks prefix PS user_data[0] in new chunk");
    Check(hd.Has(0x2C0Du) && hd.shadow.reg_array[0x2C0Du] == 0x55667788u,
          "rollover sync walks prefix PS user_data[1] in new chunk");
}

void TestResetOnSubmitClearsKnownAndExpectedNext() {
    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    std::array<u32, 32> dcb_buf{};
    const u64 b = reinterpret_cast<u64>(dcb_buf.data());
    const u64 e = b + dcb_buf.size() * 4;

    HookDirectWriteReg(hd, b, e, b, 12u, 0xC24Du, 1u, &ref, 1);
    Check(hd.Has(0xC24Du) && hd.expected_next_cmdptr == b + 12u,
          "hook set 0xC24D and advanced expected_next_cmdptr");

    // Simulate OnSubmitGfx / ResolveAddrStream resetting ref's walk state and known bits.
    ref.walk_begin = 0;
    ref.walk_end = 0;
    ref.walk_cursor = 0;
    ref.known.fill(0);
    ref.written_snapshot_words.clear();
    ResetHookDirectFromStream(hd, ref, 0, 0, 0);
    Check(!hd.Has(0xC24Du) && hd.expected_next_cmdptr == 0 && hd.walk_begin == 0,
          "ResetHookDirectFromStream clears known bits and expected_next_cmdptr on submit reset");
}

} // namespace

int main() {
    TestDirectSettersAndVersions();
    TestGapFallbackAndVerify();
    TestRenderAndDepthTargets();
    TestResetCursorAndMixedGapSync();
    TestChunkRolloverSync();
    TestResetOnSubmitClearsKnownAndExpectedNext();
    std::printf("PASS: game-vk-hook-direct-test\n");
    return 0;
}

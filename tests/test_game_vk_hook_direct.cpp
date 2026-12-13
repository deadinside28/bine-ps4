// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Unit tests for R2 (game_vk_hook_direct): direct DcbStream shadow/known/version/delta updates
// from libGnm hook arguments, automatic PM4 gap-fallback, rollover guard, and verify comparison.

#include "cp/command_processor.h"
#include "cp/cp_pm4.h"
#include "cp/gnm_direct_tag.h"
#include "platform/gnm/gnm_init_state.h"
#include "platform/gnm/gnm_pm4.h"
#include "render/game_vk_directory.h"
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

void TestUpdateShaderPreservesContextRegs() {
    ResetHookDirectCountersForTest();
    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    std::array<u32, 256> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4u;
    u64 cursor = begin;

    // Seed initial VS/PS/GS context registers via non-update Set*Shader
    const std::array<u32, 7> vs_init{0x80001000u, 0u, 0x40u, 0x80u, 0x1111u, 0x2222u, 0x3333u};
    HookDirectSetVsShader(hd, begin, end, cursor, vs_init.data(), 0u, false, &ref);
    cursor += 116u;
    Check(hd.expected_next_cmdptr == cursor, "SetVsShader advances 116B");

    // updateVsShader emits Op::Nop for context regs -> must update PGM/RSRC but preserve context!
    const std::array<u32, 7> vs_upd{0x80009000u, 0u, 0x80u, 0xC0u, 0x9999u, 0xAAAAu, 0xBBBBu};
    HookDirectSetVsShader(hd, begin, end, cursor, vs_upd.data(), 0u, true, &ref);
    cursor += 116u;
    Check(hd.expected_next_cmdptr == cursor, "UpdateVsShader advances 116B");
    Check(hd.shadow.reg_array[0x2C48u] == 0x80009000u, "UpdateVsShader updates PGM_LO");
    Check(hd.shadow.reg_array[0xA207u] == 0x3333u &&
              hd.shadow.reg_array[0xA1B1u] == 0x1111u &&
              hd.shadow.reg_array[0xA1C3u] == 0x2222u,
          "UpdateVsShader preserves context regs emitted as EmitUpdate NOPs");

    // SetPsShader350 followed by UpdatePsShader350
    const std::array<u32, 12> ps_init{0x80002000u, 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 0x10u, 0xFu};
    HookDirectSetPsShader(hd, begin, end, cursor, ps_init.data(), false, true, 160u, &ref);
    cursor += 160u;
    const std::array<u32, 12> ps_upd{0x80007000u, 0u, 9u, 10u, 99u, 98u, 97u, 96u, 95u, 94u, 93u, 0x3u};
    HookDirectSetPsShader(hd, begin, end, cursor, ps_upd.data(), true, true, 160u, &ref);
    cursor += 160u;
    Check(hd.expected_next_cmdptr == cursor, "UpdatePsShader350 advances 160B");
    Check(hd.shadow.reg_array[0x2C08u] == 0x80007000u, "UpdatePsShader350 updates PGM_LO");
    Check(hd.shadow.reg_array[0xA203u] == 0x10u && hd.shadow.reg_array[0xA08Fu] == 0xFu,
          "UpdatePsShader350 preserves DB_SHADER_CONTROL and CB_SHADER_MASK");

    // UpdatePsShader350(nullptr): clears PGM_LO, preserves DB_SHADER_CONTROL, sets CB_SHADER_MASK=0xF
    HookDirectSetPsShader(hd, begin, end, cursor, nullptr, true, true, 160u, &ref);
    cursor += 160u;
    Check(hd.shadow.reg_array[0x2C08u] == 0u && hd.shadow.reg_array[0xA203u] == 0x10u &&
              hd.shadow.reg_array[0xA08Fu] == 0xFu,
          "UpdatePsShader350(nullptr) matches gnm_commands.cpp PsShader(nullptr, update=true, sdk350=true)");

    // SetGsShader followed by UpdateGsShader
    const std::array<u32, 7> gs_init{0x80003000u, 0u, 1u, 2u, 0x55u, 0x66u, 0x77u};
    HookDirectSetGsShader(hd, begin, end, cursor, gs_init.data(), false, &ref);
    cursor += 116u;
    const std::array<u32, 7> gs_upd{0x80004000u, 0u, 3u, 4u, 0xCCu, 0xDDu, 0xEEu};
    HookDirectSetGsShader(hd, begin, end, cursor, gs_upd.data(), true, &ref);
    cursor += 116u;
    Check(hd.shadow.reg_array[0x2C88u] == 0x80004000u && hd.shadow.reg_array[0xA29Bu] == 0x66u,
          "UpdateGsShader updates PGM_LO and preserves context regs");
}

void TestUserDataRegionAndShaderPacketBytes() {
    const std::array<u32, 6> region_vals{1u, 2u, 3u, 4u, 5u, 6u};
    Check(UserDataRegionPacketBytes(2u, 6u, region_vals.data()) == (4u + 6u) * 4u,
          "setUserDataRegion packet bytes == (4 + count) * 4");
    Check(UserDataRegionPacketBytes(14u, 4u, region_vals.data()) == 0u,
          "setUserDataRegion overflow slot returns 0");
    Check(UserDataRegionPacketBytes(0u, 0u, region_vals.data()) == 0u,
          "setUserDataRegion zero count returns 0");

    const std::array<u32, 7> valid_vs{0x80001000u, 0u, 0x40u, 0x80u, 0u, 4u, 0u};
    const std::array<u32, 7> bad_hi_vs{0x80001000u, 1u, 0x40u, 0x80u, 0u, 4u, 0u};
    Check(VsShaderPacketBytes(valid_vs.data(), 0u) == 116u, "VsShaderPacketBytes valid == 116B");
    Check(VsShaderPacketBytes(nullptr, 0u) == 0u, "VsShaderPacketBytes nullptr == 0B");
    Check(VsShaderPacketBytes(bad_hi_vs.data(), 0u) == 0u, "VsShaderPacketBytes hi!=0 == 0B");
    Check(PsShaderPacketBytes(nullptr, 160u) == 160u, "PsShaderPacketBytes nullptr == 160B");
    Check(LsShaderPacketBytes(valid_vs.data(), 0u) == 92u, "LsShaderPacketBytes valid == 92B");
    Check(EsShaderPacketBytes(valid_vs.data(), 0u) == 80u, "EsShaderPacketBytes valid == 80B");
    Check(GsShaderPacketBytes(valid_vs.data()) == 116u,
          "GsShaderPacketBytes valid == 116B");
}

void TestShadowLostOnUncoveredGapAndClearStateRecovery() {
    ResetHookDirectCountersForTest();
    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    std::array<u32, 64> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4u;

    // Hooked reg write at offset 0 (3 dwords = 12B)
    HookDirectWriteReg(hd, begin, end, begin, 12u, 0xA08Eu, 0xFu, &ref, 1);
    Check(!hd.shadow_lost, "initially not shadow_lost");

    // Place an unwalkable IndirectBuffer packet at offset 3 (4 dwords = 16B)
    dcb_buf[3] = MakeType3(BbCp::Op::IndirectBuffer, 3);
    dcb_buf[4] = 0x10000000u;
    dcb_buf[5] = 0u;
    dcb_buf[6] = 16u;

    // Sync across [begin+12, begin+28) must flag shadow_lost and increment uncovered_ops
    HookDirectWriteReg(hd, begin, end, begin + 28u, 12u, 0xA200u, 1u, &ref, 2);
    Check(hd.shadow_lost, "IndirectBuffer in gap marks shadow_lost");
    Check(GetHookDirectStats().uncovered_ops == 1u, "uncovered_ops incremented on IndirectBuffer");

    // ClearState recovers shadow_lost
    HookDirectClearState(hd, begin, end, begin + 40u, 8u, &ref);
    Check(!hd.shadow_lost && hd.clear_state_seen, "ClearState recovers shadow_lost");

    // Invalid type-0 packet in gap also marks shadow_lost
    dcb_buf[12] = 0u; // PM4 type 0 -> Invalid
    HookDirectWriteReg(hd, begin, end, begin + 56u, 12u, 0xA200u, 2u, &ref, 3);
    Check(hd.shadow_lost, "Type-0 invalid word in gap marks shadow_lost");
    Check(GetHookDirectStats().uncovered_ops == 2u, "uncovered_ops == 2");
}

} // namespace

void TestDirtyFlagsPropagationOnStateView() {
    DcbStream s{};
    s.shadow.SetDefaults();
    s.dirty_flags = DirtyFlags::kNone;
    s.dirty_vs_ud_slots = 0u;
    s.dirty_ps_ud_slots = 0u;
    HookDirectStateView view{
        s.shadow,
        s.known,
        s.written_snapshot_words,
        s.seed_version,
        s.static_regs_version,
        s.dynamic_version,
        s.clear_state_seen,
        s.predicated,
        nullptr,
        &s.dirty_flags,
        &s.dirty_vs_ud_slots,
        &s.dirty_ps_ud_slots,
    };

    const u32 ud_val = 0x12345678u;
    ApplyHookWriteUserData(view, 2u /*VS*/, 0u, 1u, &ud_val, 0x1076420u);
    Check((s.dirty_flags & DirtyFlags::kVsUd) != 0u, "ApplyHookWriteUserData sets kVsUd");
    Check((s.dirty_vs_ud_slots & 1u) != 0u, "ApplyHookWriteUserData sets VS UD slot 0");

    s.dirty_flags = DirtyFlags::kNone;
    ApplyHookWriteReg(view, 0xA200u, 0x7u);
    Check(s.dirty_flags == DirtyFlags::kDynamicRegs,
          "ApplyHookWriteReg(0xA200) sets kDynamicRegs");

    s.dirty_flags = DirtyFlags::kNone;
    ApplyHookWriteReg(view, 0xC242u, 4u);
    Check((s.dirty_flags & DirtyFlags::kStaticRegs) != 0u,
          "ApplyHookWriteReg(0xC242) sets static dirty bit");

    s.dirty_flags = DirtyFlags::kNone;
    ApplyHookClearState(view);
    Check(s.dirty_flags == DirtyFlags::kAll, "ApplyHookClearState sets kAll");
}

void TestHookDirectDrawIndexInlineAndRollover() {
    ResetHookDirectCountersForTest();
    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    std::array<u32, 64> dcb_buf{};
    const u64 begin = reinterpret_cast<u64>(dcb_buf.data());
    const u64 end = begin + dcb_buf.size() * 4u;

    // Seed high byte of VgtDmaBaseHi via SetContextReg so we verify upper 24 bits are preserved.
    dcb_buf[0] = MakeType3(BbCp::Op::SetContextReg, 2);
    dcb_buf[1] = BbCp::Reg::VgtDmaBaseHi - BbCp::Bank::Context;
    dcb_buf[2] = 0xAB000000u;
    HookDirectWriteReg(hd, begin, end, begin, 12u, BbCp::Reg::VgtDmaBaseHi, 0xAB000000u, &ref, 1);
    ApplyPm4Ref(ref, &dcb_buf[0], 2);

    // At dword 3 (cmdptr = begin + 12): simulate `dcb.drawIndex(inline)?` (`0x10740a0`)
    // with `indexCount = 6`, `indicesSizeInBytes = 12` -> `inline_dwords = 3`,
    // `inline_nop_dwords = 5` (20B NOP), `inline_ib_addr = cmdptr + 8`, followed by 6-dword
    // `DRAW_INDEX_2` (24B) -> total advance = 44B (11 dwords), reserved = 52B (13 dwords).
    const u64 cmdptr = begin + 3u * 4u;
    const u64 inline_ib_addr = cmdptr + 8u;
    HookDirectNoteDrawInline(hd, begin, end, cmdptr, 5u, 6u, inline_ib_addr, &ref);
    Check(hd.expected_next_cmdptr == cmdptr + 44u,
          "HookDirectNoteDrawInline advances cursor by (inline_nop_dwords + 6) * 4 == 44B");

    // Now simulate the guest writing the actual inline NOP + DRAW_INDEX_2 packets after hook entry:
    dcb_buf[3] = MakeType3(BbCp::Op::Nop, 4); // 5 dwords total
    dcb_buf[4] = 0x68750000u;
    dcb_buf[5] = 0x00010000u;
    dcb_buf[6] = 0x00020001u;
    dcb_buf[7] = 0x00030002u;
    dcb_buf[8] = MakeType3(BbCp::Op::DrawIndex2, 5); // 6 dwords total
    dcb_buf[9] = 6u;
    dcb_buf[10] = u32(inline_ib_addr);
    dcb_buf[11] = u32(inline_ib_addr >> 32);
    dcb_buf[12] = 6u;
    dcb_buf[13] = 0u;

    ApplyPm4Ref(ref, &dcb_buf[3], 4);
    ApplyPm4Ref(ref, &dcb_buf[8], 5);
    ref.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1);
    ref.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2);
    ref.MarkKnown(BbCp::Reg::VgtNumIndices, 1);
    ref.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1);
    ref.walk_begin = begin;
    ref.walk_end = end;
    ref.walk_cursor = begin + 14u * 4u;

    Check(VerifyHookDirectAgainstStream(hd, ref, begin, end, ref.walk_cursor, true),
          "HookDirectNoteDrawInline matches PM4 NOP + DrawIndex2 bit-for-bit with 0 gap bytes");
    Check(GetHookDirectStats().direct_draws == 1u && GetHookDirectStats().gap_bytes == 0u,
          "inline draw counted as direct draw with 0 gap bytes");

    // Rollover check: if only 48B remain (`>= 44B` advance, `< 52B` 0x10740a0 reservation),
    // HookDirectNoteDrawInline must treat it as a rollover (`expected_next_cmdptr == 0`).
    const u64 tight_end = ref.walk_cursor + 48u;
    HookDirectNoteDrawInline(hd, begin, tight_end, ref.walk_cursor, 5u, 6u,
                             ref.walk_cursor + 8u, &ref);
    Check(hd.expected_next_cmdptr == 0u,
          "HookDirectNoteDrawInline detects rollover when < (inline_nop_dwords + 8) * 4 bytes remain");
}


void WalkPm4BufferIntoRef(DcbStream& ref, const u32* words, u32 total_words) {
    u32 i = 0;
    while (i < total_words) {
        const u32 hdr = words[i];
        Check(((hdr >> 30) & 3u) == 3u, "expected Type-3 PM4 header");
        const u32 body = ((hdr >> 16) & 0x3FFFu) + 1u;
        Check(i + 1u + body <= total_words, "PM4 packet fits buffer");
        const BbCp::Op op = BbCp::Header{hdr}.Opcode();
        if (op == BbCp::Op::ClearState) {
            ref.shadow.SetDefaults();
            ref.known.fill(~0ull);
            ref.clear_state_seen = true;
        } else {
            ApplyPm4Ref(ref, &words[i], body);
            if (op == BbCp::Op::NumInstances) {
                ref.MarkKnown(BbCp::Reg::VgtNumInstances, 1);
            } else if (op == BbCp::Op::DrawIndex2) {
                ref.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1);
                ref.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2);
                ref.MarkKnown(BbCp::Reg::VgtNumIndices, 1);
                ref.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1);
            } else if (op == BbCp::Op::DrawIndexOffset2) {
                ref.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1);
                ref.MarkKnown(BbCp::Reg::VgtNumIndices, 1);
                ref.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1);
            } else if (op == BbCp::Op::DrawIndexAuto) {
                ref.MarkKnown(BbCp::Reg::VgtNumIndices, 1);
                ref.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1);
            }
        }
        i += 1u + body;
    }
}

template <std::size_t N>
void VerifySingleInitKind(BbCp::GnmDirect::InitStateKind kind, u32 total_words,
                          const std::array<u32, N>& prefix_and_body, const char* label) {
    ResetHookDirectCountersForTest();
    std::vector<u32> buf(total_words, 0xDEADBEEFu);
    std::memcpy(buf.data(), prefix_and_body.data(), prefix_and_body.size() * sizeof(u32));
    BbGnm::Pm4::PadTo(buf.data() + prefix_and_body.size(), buf.data() + total_words);

    DcbStream ref{};
    ref.shadow.SetDefaults();
    // Pre-dirty arbitrary registers before init to verify ClearState resets all 0xD000 words!
    ref.shadow.reg_array[0xA08Eu] = 0x12345678u;
    ref.shadow.reg_array[0x2C08u] = 0xCAFEBABEu;
    ref.MarkKnown(0xA08Eu, 1);
    ref.MarkKnown(0x2C08u, 1);

    HookDirectStream hd{};
    const u64 begin = reinterpret_cast<u64>(buf.data());
    const u64 end = begin + total_words * 4u;
    ResetHookDirectFromStream(hd, ref, begin, end, begin);

    WalkPm4BufferIntoRef(ref, buf.data(), total_words);
    ref.walk_begin = begin;
    ref.walk_end = end;
    ref.walk_cursor = end;

    HookDirectInitState(hd, begin, end, begin, total_words * 4u, kind, &ref,
                        0x90000000u + u32(kind));
    Check(hd.expected_next_cmdptr == end, label);
    Check(VerifyHookDirectAgainstStream(hd, ref, begin, end, end, true), label);
    for (u32 c_w = Gcn::kCompactShGfxBase; c_w < Gcn::Regs::CompactNumWords; ++c_w)
        if (const u32 w = Gcn::CompactWordToPm4(c_w); w != 0u) {
        if (ref.shadow.reg_array[w] != hd.shadow.reg_array[w] || ref.Has(w) != hd.Has(w)) {
            std::fprintf(stderr, "InitState(%s) reg 0x%04X mismatch: ref=0x%08X hd=0x%08X\n",
                         label, w, ref.shadow.reg_array[w], hd.shadow.reg_array[w]);
            std::exit(1);
        }
    }
    Check(GetHookDirectStats().gap_bytes == 0u && GetHookDirectStats().verify_mismatches == 0u,
          label);
}

void TestStage1InitStateBitExact() {
    using Kind = BbCp::GnmDirect::InitStateKind;
    using namespace BbGnm::InitState;
    VerifySingleInitKind(Kind::HwBase, HwInitWords, BbGnm::Pm4::Join(ClearAndSync, HwBase),
                         "InitState::HwBase 0xD000 bit-exact");
    VerifySingleInitKind(Kind::Hw175, HwInitWords, BbGnm::Pm4::Join(ClearAndSync, Hw175),
                         "InitState::Hw175 0xD000 bit-exact");
    VerifySingleInitKind(Kind::Hw200, HwInitWords, BbGnm::Pm4::Join(ClearAndSync, Hw200),
                         "InitState::Hw200 0xD000 bit-exact");
    VerifySingleInitKind(Kind::Hw350, HwInitWords, BbGnm::Pm4::Join(ClearAndSync, Hw350),
                         "InitState::Hw350 0xD000 bit-exact");
    VerifySingleInitKind(Kind::Context, ContextWords, Context,
                         "InitState::Context 0xD000 bit-exact");
    VerifySingleInitKind(Kind::Context400, Context400Words, Context400,
                         "InitState::Context400 0xD000 bit-exact");
}

void TestStage1DirectHleShadersTagsAndDraws() {
    ResetHookDirectCountersForTest();
    // 1. Tag packing / unpacking round-trip on 48-bit host command-buffer pointers.
    std::vector<u32> dcb_buf(512, 0);
    const u64 raw_va = reinterpret_cast<u64>(dcb_buf.data());
    const u64 tagged = BbCp::GnmDirect::PackRawCmdbuf(dcb_buf.data());
    Check(BbCp::GnmDirect::IsRawCmdbuf(tagged), "PackRawCmdbuf sets high tag bit");
    Check(!BbCp::GnmDirect::IsRawCmdbuf(raw_va), "plain user-space VA does not have tag bit");
    Check(BbCp::GnmDirect::UnpackRawCmdbuf(tagged) == raw_va,
          "UnpackRawCmdbuf recovers exact 48-bit pointer");

    DcbStream ref{};
    ref.shadow.SetDefaults();
    HookDirectStream hd{};
    const u64 begin = raw_va;
    const u64 end = begin + dcb_buf.size() * 4u;
    ResetHookDirectFromStream(hd, ref, begin, end, begin);
    u32* cur = dcb_buf.data();

    // 2. Embedded VS + Embedded PS with 48-bit host VAs (`pgm_hi != 0`, `<= 0xFF`).
    const std::array<u32, 7> emb_vs{0x12345600u, 0x7Fu, 0x000F0041u, 0x00000004u,
                                    0u,          4u,    0u};
    {
        u32* start = cur;
        cur = BbGnm::Pm4::EmitSh(cur, 0x48u, emb_vs[0], emb_vs[1]);
        cur = BbGnm::Pm4::EmitSh(cur, 0x4Au, emb_vs[2], emb_vs[3]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x207u, emb_vs[6]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x1B1u, emb_vs[4]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x1C3u, emb_vs[5]);
        BbGnm::Pm4::PadTo(cur, start + 29u);
        cur = start + 29u;
        WalkPm4BufferIntoRef(ref, start, 29u);
        HookDirectSetEmbeddedVsShader(hd, begin, end, reinterpret_cast<u64>(start), emb_vs.data(),
                                      &ref);
    }

    const std::array<u32, 12> emb_ps{0x89ABCD00u, 0x55u, 0x002C0040u, 0x2u,  0u,   0x4u,
                                     0x2u,        0x2u,  0u,          0u,    0x10u, 0xFu};
    {
        u32* start = cur;
        cur = BbGnm::Pm4::EmitSh(cur, 0x08u, emb_ps[0], emb_ps[1]);
        cur = BbGnm::Pm4::EmitSh(cur, 0x0Au, emb_ps[2], emb_ps[3]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x1C4u, emb_ps[4], emb_ps[5]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x1B3u, emb_ps[6], emb_ps[7]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x1B6u, emb_ps[8]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x1B8u, emb_ps[9]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x203u, emb_ps[10]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x08Fu, emb_ps[11]);
        BbGnm::Pm4::PadTo(cur, start + 40u);
        cur = start + 40u;
        WalkPm4BufferIntoRef(ref, start, 40u);
        HookDirectSetEmbeddedPsShader(hd, begin, end, reinterpret_cast<u64>(start), emb_ps.data(),
                                      160u, &ref);
    }

    // 3. HS Set + HS Update (exact ls_hs_config = 0x00040808).
    const std::array<u32, 7> hs_set{0x80005000u, 0u, 0x11u, 0x22u, 0x33u, 0x44u, 0x55u};
    {
        u32* start = cur;
        cur = BbGnm::Pm4::EmitSh(cur, 0x108u, hs_set[0], 0u);
        cur = BbGnm::Pm4::EmitSh(cur, 0x10Au, hs_set[2], hs_set[3]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x286u, hs_set[5], hs_set[6]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x2DBu, hs_set[4]);
        cur = BbGnm::Pm4::EmitCtx(cur, 0x2D6u, 0x00040808u);
        BbGnm::Pm4::PadTo(cur, start + 30u);
        cur = start + 30u;
        WalkPm4BufferIntoRef(ref, start, 30u);
        HookDirectSetHsShader(hd, begin, end, reinterpret_cast<u64>(start), hs_set.data(),
                              0x00040808u, false, &ref, true);
    }
    const std::array<u32, 7> hs_upd{0x80006000u, 0u, 0x99u, 0xAAu, 0xFFu, 0xEEu, 0xDDu};
    {
        u32* start = cur;
        cur = BbGnm::Pm4::EmitSh(cur, 0x108u, hs_upd[0], 0u);
        cur = BbGnm::Pm4::EmitSh(cur, 0x10Au, hs_upd[2], hs_upd[3]);
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::Nop, false, false, 0xC01E0286u, hs_upd[5], hs_upd[6]);
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::Nop, false, false, 0xC01E02DBu, hs_upd[4]);
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::Nop, false, false, 0xC01E02D6u, 0xDEADBEEFu);
        BbGnm::Pm4::PadTo(cur, start + 30u);
        cur = start + 30u;
        WalkPm4BufferIntoRef(ref, start, 30u);
        HookDirectSetHsShader(hd, begin, end, reinterpret_cast<u64>(start), hs_upd.data(),
                              0xDEADBEEFu, true, &ref, true);
    }

    // 4. VGT control (`0xA2AA`) + Marker raw advance (`5` dwords = 20B).
    {
        u32* start = cur;
        cur = BbGnm::Pm4::EmitCtx(cur, 0x2AAu, 0x000100FFu);
        WalkPm4BufferIntoRef(ref, start, 3u);
        HookDirectWriteReg(hd, begin, end, reinterpret_cast<u64>(start), 12u, 0xA2AAu, 0x000100FFu,
                           &ref, u32(BbCp::GnmDirect::RawHookId::VgtControl));
    }
    {
        u32* start = cur;
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::Nop, false, false, 0x68750001u, 0x54455354u, 0u, 0u);
        WalkPm4BufferIntoRef(ref, start, 5u);
        HookDirectAdvanceRaw(hd, begin, end, reinterpret_cast<u64>(start), 20u, &ref,
                             u32(BbCp::GnmDirect::RawHookId::Marker));
    }

    // 5. Imported DrawIndex (10 dwords = 40B), DrawIndexAuto (7 dwords = 28B), and DrawIndexOffset (9 dwords = 36B).
    {
        u32* start = cur;
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::DrawIndex2, false, false, 180u, 0x44332210u, 0x12u, 180u, 0u);
        cur = BbGnm::Pm4::EmitPadding(cur, 3u); // 4-dword NOP
        WalkPm4BufferIntoRef(ref, start, 10u);
        HookDirectNoteDraw(hd, begin, end, reinterpret_cast<u64>(start), 0u /*DrawIndex*/, 180u,
                           0x0000001244332210ull, 40u, &ref);
    }
    {
        u32* start = cur;
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::DrawIndexAuto, false, false, 3u, 2u);
        cur = BbGnm::Pm4::EmitPadding(cur, 3u); // 4-dword NOP
        WalkPm4BufferIntoRef(ref, start, 7u);
        HookDirectNoteDraw(hd, begin, end, reinterpret_cast<u64>(start), 1u /*DrawIndexAuto*/, 3u,
                           0ull, 28u, &ref);
    }
    {
        u32* start = cur;
        cur = BbGnm::Pm4::Emit(cur, BbGnm::Pm4::Op::DrawIndexOffset2, false, false, 72u,
                               0x1234u, 72u, 0u);
        cur = BbGnm::Pm4::EmitPadding(cur, 3u); // 4-dword NOP
        WalkPm4BufferIntoRef(ref, start, 9u);
        HookDirectNoteDraw(hd, begin, end, reinterpret_cast<u64>(start), 2u /*DrawIndexOffset*/,
                           72u, 0x1234ull, 36u, &ref);
    }

    const u64 final_cursor = reinterpret_cast<u64>(cur);
    ref.walk_begin = begin;
    ref.walk_end = end;
    ref.walk_cursor = final_cursor;
    Check(hd.expected_next_cmdptr == final_cursor,
          "Stage 1 direct HLE sequence keeps exact expected_next_cmdptr");
    Check(VerifyHookDirectAgainstStream(hd, ref, begin, end, final_cursor, true),
          "Stage 1 direct HLE sequence matches PM4 reference with 0 mismatches");
    for (u32 c_w = Gcn::kCompactShGfxBase; c_w < Gcn::Regs::CompactNumWords; ++c_w)
        if (const u32 w = Gcn::CompactWordToPm4(c_w); w != 0u) {
        Check(ref.shadow.reg_array[w] == hd.shadow.reg_array[w] && ref.Has(w) == hd.Has(w),
              "Stage 1 direct HLE sequence matches all 0xD000 words");
    }
    const HookDirectStats st = GetHookDirectStats();
    Check(st.gap_bytes == 0u && st.verify_mismatches == 0u,
          "Stage 1 direct HLE sequence incurred 0 gap bytes and 0 mismatches");
}

void TestHotpathOptStaticsAndBatchWrite() {
    // 1. SnapshotMatchesWrittenStaticsCompact parity vs legacy (BB_GAME_VK_HOTPATH_OPT=1 vs 0).
    Gcn::Regs base{};
    base.SetDefaults();
    base.reg_array[0x2C08u] = 0x1000u; // PS program LO
    base.reg_array[0xA08Fu] = 0xFFFu; // CB_SHADER_MASK (slots 0..2)
    base.reg_array[0xA08Eu] = 0xFFFu; // CB_TARGET_MASK (slots 0..2)
    base.reg_array[0xA1B6u] = 6u;   // SPI_PS_IN_CONTROL: 6 interpolators
    base.reg_array[0xA202u] = 0x00CC0010u; // CB_COLOR_CONTROL: Normal
    base.reg_array[0xA1E3u] = 0x00010101u; // CB_BLEND3_CONTROL
    base.reg_array[0xA318u + 2u * 15u] = 0x1000u; // CB_COLOR2_BASE
    base.reg_array[0xA318u + 2u * 15u + 4u] = 0x00000028u; // CB_COLOR2_INFO
    base.reg_array[0xA010u] = 0x00000003u; // DB_Z_INFO
    base.reg_array[0xA012u] = 0x2000u;     // DB_Z_READ_BASE
    base.reg_array[0xA191u + 4u] = 0x00000014u; // SPI_PS_INPUT_CNTL_4

    PipelineRegSnapshot snap{};
    CaptureRegSnapshot(base, snap);

    Gcn::Regs shadow = base;
    CompactKnownMask written{};
    // Empty written mask -> match in both modes.
    Check(SnapshotMatchesWrittenStaticsCompact(snap, shadow, written.pages, Gcn::Regs::NumRegs),
          "Compact statics match on empty written mask");

    auto verify_parity = [&](u32 word, u32 new_val, StaticsMismatchKind expected) {
        Gcn::Regs s = base;
        s.reg_array[word] = new_val;
        CompactKnownMask w{};
        (void)w.TestAndSet(word);
        setenv("BB_GAME_VK_HOTPATH_OPT", "1", 1);
        bb_env_invalidate_cache();
        const StaticsMismatchKind k_opt =
            DiagnoseSnapshotStaticsMismatch(snap, s, w, Gcn::Regs::NumRegs);
        const bool m_opt = SnapshotMatchesWrittenStatics(snap, s, w, Gcn::Regs::NumRegs);
        setenv("BB_GAME_VK_HOTPATH_OPT", "0", 1);
        bb_env_invalidate_cache();
        const StaticsMismatchKind k_leg =
            DiagnoseSnapshotStaticsMismatch(snap, s, w, Gcn::Regs::NumRegs);
        const bool m_leg = SnapshotMatchesWrittenStatics(snap, s, w, Gcn::Regs::NumRegs);
        unsetenv("BB_GAME_VK_HOTPATH_OPT");
        bb_env_invalidate_cache();
        Check(k_opt == expected && k_leg == expected && m_opt == m_leg && !m_opt,
              "Compact and legacy SnapshotMatchesWrittenStatics match identically");
    };
    verify_parity(0xA1E3u, 0x00020202u, StaticsMismatchKind::BlendControl);
    verify_parity(0xA318u + 2u * 15u + 4u, 0x0000003Cu, StaticsMismatchKind::ColorInfoBoundFormat);
    verify_parity(0xA010u, 0x00000001u, StaticsMismatchKind::DbZInfoActive);
    verify_parity(0xA191u + 4u, 0x00000099u, StaticsMismatchKind::SpiPsInputs);

    // 2. Multi-word unchanged WriteRegWordBatchView fast path + deferred dirty_lines via ApplyHookSetVsShader.
    setenv("BB_GAME_VK_HOTPATH_OPT", "1", 1);
    bb_env_invalidate_cache();
    DcbStream stream{};
    stream.shadow.SetDefaults();
    stream.known.fill(0ull);
    stream.dirty_lines = {0ull, 0ull};
    stream.dirty_lines_tracked = true;
    SpanDeltaTracker delta{};
    HookDirectStateView view{
        stream.shadow,
        stream.known,
        stream.written_snapshot_words,
        stream.seed_version,
        stream.static_regs_version,
        stream.dynamic_version,
        stream.clear_state_seen,
        stream.predicated,
        &delta,
        &stream.dirty_flags,
        &stream.dirty_vs_ud_slots,
        &stream.dirty_ps_ud_slots,
        &stream.dirty_lines,
    };

    const std::array<u32, 7> vs_regs{0x80001000u, 0u, 0x11223344u, 0x55667788u, 0x10u, 0x20u, 0x30u};
    ApplyHookSetVsShader(view, vs_regs.data(), 0u, false);
    Check((stream.dirty_lines[0] | stream.dirty_lines[1]) != 0ull,
          "First multi-word shader write marks dirty_lines");
    const u64 seed_v1 = stream.seed_version;
    const u64 static_v1 = stream.static_regs_version;

    // Clear dirty_lines and rewrite identical shader -> fast skip must NOT dirty lines.
    stream.dirty_lines = {0ull, 0ull};
    delta.Clear();
    ApplyHookSetVsShader(view, vs_regs.data(), 0u, false);
    Check(stream.dirty_lines[0] == 0ull && stream.dirty_lines[1] == 0ull,
          "Unchanged multi-word shader batch leaves dirty_lines clear");
    Check(stream.seed_version == seed_v1 && stream.static_regs_version == static_v1,
          "Unchanged multi-word shader batch leaves versions unchanged");
    delta.CommitDraw();
    std::vector<std::pair<u32, u32>> finalized_writes{};
    bool has_ib = false, has_it = false, has_ni = false, has_th = false;
    u64 ib_val = 0;
    u32 it_val = 0, ni_val = 0;
    delta.Finalize(finalized_writes, has_ib, ib_val, has_it, it_val, has_ni, ni_val, has_th, true);
    Check(finalized_writes.size() == 7u,
          "Unchanged multi-word shader batch still records delta");
    delta.Clear();

    // Modify one word (program address LO) -> marks dirty_lines and bumps seed_version.
    auto vs_regs2 = vs_regs;
    vs_regs2[0] = 0x80002000u;
    ApplyHookSetVsShader(view, vs_regs2.data(), 0u, false);
    Check((stream.dirty_lines[0] | stream.dirty_lines[1]) != 0ull,
          "Modified multi-word shader batch marks dirty_lines");
    Check(stream.seed_version > seed_v1,
          "Modified multi-word shader batch bumps seed_version");
    unsetenv("BB_GAME_VK_HOTPATH_OPT");
    bb_env_invalidate_cache();
}

void TestParseHookDirectModeDefaultAndRollback() {
#ifndef _WIN32
    unsetenv("BB_GAME_VK_DIRECT_HOOK_DIRECT");
    bb_env_invalidate_cache();
    Check(ParseHookDirectModeForTest() == HookDirectMode::On,
          "BB_GAME_VK_DIRECT_HOOK_DIRECT unset defaults to On");
    Check(GetHookDirectMode() == HookDirectMode::On,
          "GetHookDirectMode() defaults to On when unset");

    setenv("BB_GAME_VK_DIRECT_HOOK_DIRECT", "", 1);
    bb_env_invalidate_cache();
    Check(ParseHookDirectModeForTest() == HookDirectMode::On,
          "BB_GAME_VK_DIRECT_HOOK_DIRECT empty defaults to On");

    for (const char* off_val : {"0", "off", "OFF"}) {
        setenv("BB_GAME_VK_DIRECT_HOOK_DIRECT", off_val, 1);
        bb_env_invalidate_cache();
        Check(ParseHookDirectModeForTest() == HookDirectMode::Off,
              "BB_GAME_VK_DIRECT_HOOK_DIRECT explicit off rolls back to Off");
    }
    for (const char* verify_val : {"verify", "VERIFY"}) {
        setenv("BB_GAME_VK_DIRECT_HOOK_DIRECT", verify_val, 1);
        bb_env_invalidate_cache();
        Check(ParseHookDirectModeForTest() == HookDirectMode::Verify,
              "BB_GAME_VK_DIRECT_HOOK_DIRECT verify selects Verify");
    }
    for (const char* on_val : {"1", "on", "ON", "true"}) {
        setenv("BB_GAME_VK_DIRECT_HOOK_DIRECT", on_val, 1);
        bb_env_invalidate_cache();
        Check(ParseHookDirectModeForTest() == HookDirectMode::On,
              "BB_GAME_VK_DIRECT_HOOK_DIRECT explicit on selects On");
    }

    unsetenv("BB_GAME_VK_DIRECT_HOOK_DIRECT");
    bb_env_invalidate_cache();
#endif
}

void TestDirtyFastPathHitsAndInvalidations() {
    SetDirtyFastPathForTest(-1);
    Check(DirtyFastPathEnabled(), "BB_GAME_VK_DIRTY_FASTPATH defaults to enabled");

    DcbStream stream{};
    stream.serial = 42u;
    stream.shadow.SetDefaults();
    HookDirectStateView view{
        stream.shadow,
        stream.known,
        stream.written_snapshot_words,
        stream.seed_version,
        stream.static_regs_version,
        stream.dynamic_version,
        stream.clear_state_seen,
        stream.predicated,
        nullptr,
        &stream.dirty_flags,
        &stream.dirty_vs_ud_slots,
        &stream.dirty_ps_ud_slots,
        &stream.dirty_lines,
    };

    // Seed baseline state via HookDirect writes, then clear dirty bits as after draw N-1.
    const u32 blend_init = 0x12340001u;
    const u32 depth_init = 0x00000007u;
    const u32 vs_ud_init[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    const u32 ps_ud_init[4] = {10u, 20u, 30u, 40u};
    ApplyHookWriteRegRange(view, 0xA1E0u, 1u, &blend_init);
    ApplyHookWriteRegRange(view, 0xA200u, 1u, &depth_init);
    ApplyHookWriteRegRange(view, 0x2C4Cu, 8u, vs_ud_init);
    ApplyHookWriteRegRange(view, 0x2C0Cu, 4u, ps_ud_init);
    stream.ClearDirty();

    DirtyFastPathKey prev{};
    prev.valid = true;
    prev.self_contained = true;
    prev.instanced = false;
    prev.scene_mip_bias_active = false;
    prev.stream_serial = stream.serial;
    prev.pass_env_seq = 100u;
    prev.directory_generation = 7u;
    prev.static_regs_version = stream.static_regs_version;
    prev.dynamic_version = stream.dynamic_version;
    prev.vs = 0x80001000ull;
    prev.ps = 0x80002000ull;
    prev.fetch_addr = 0x80003000ull;
    prev.vs_material_mask = u16(3u << 2); // VS slots 2..3
    prev.ps_material_mask = u16(3u << 0); // PS slots 0..1
    prev.fetch_ud_mask = u16(3u << 4);    // VS slots 4..5
    prev.has_aux_stage = false;
    prev.has_external_table = true;

    auto make_live = [&]() -> DirtyFastPathLive {
        return DirtyFastPathLive{
            .enabled = DirtyFastPathEnabled(),
            .span_open = true,
            .any_draw = true,
            .is_indirect = false,
            .res_epoch_match = true,
            .res_tags_valid = true,
            .srt_stamps_hold = true,
            .self_contained = true,
            .instanced = false,
            .scene_mip_bias_active = false,
            .stream_serial = stream.serial,
            .pass_env_seq = 100u,
            .directory_generation = 7u,
            .static_regs_version = stream.static_regs_version,
            .dynamic_version = stream.dynamic_version,
            .vs = prev.vs,
            .ps = prev.ps,
            .hs = 0u,
            .ds = 0u,
            .gs = 0u,
            .fetch_addr = prev.fetch_addr,
            .dirty_flags = stream.dirty_flags,
            .dirty_vs_ud_slots = stream.dirty_vs_ud_slots,
            .dirty_ps_ud_slots = stream.dirty_ps_ud_slots,
        };
    };

    // 1. Clean consecutive draw -> all four fast paths hit.
    {
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(d.same_pipeline && d.same_dynamic && d.same_vb && d.same_ud,
              "clean consecutive draw hits all 4 dirty fast paths");
    }

    // 2. Rollback BB_GAME_VK_DIRTY_FASTPATH=0 disables all fast paths cleanly.
    {
        SetDirtyFastPathForTest(0);
        Check(!DirtyFastPathEnabled(), "SetDirtyFastPathForTest(0) disables fastpath");
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(!d.same_pipeline && !d.same_dynamic && !d.same_vb && !d.same_ud,
              "rollback=0 disables all dirty fast paths");
        SetDirtyFastPathForTest(1);
    }

    // 3. Non-material / non-fetch VS UD slot (slot 0: per-draw transform CBV) -> same_pipeline,
    //    same_dynamic, same_vb stay true; same_ud becomes false.
    {
        const u32 new_cbv[2] = {0x99990001u, 0x99990002u};
        ApplyHookWriteRegRange(view, 0x2C4Cu + 0u, 2u, new_cbv);
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(d.same_pipeline && d.same_dynamic && d.same_vb && !d.same_ud,
              "VS CBV slot change keeps pipeline/dynamic/VB fastpath and invalidates same_ud");
        stream.ClearDirty();
    }

    // 4. VS fetch UD slot (slot 4) -> same_pipeline & same_dynamic hold; same_vb & same_ud miss.
    {
        const u32 new_vb_tbl[2] = {0xAAAA0001u, 0x00000002u};
        ApplyHookWriteRegRange(view, 0x2C4Cu + 4u, 2u, new_vb_tbl);
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(d.same_pipeline && d.same_dynamic && !d.same_vb && !d.same_ud,
              "VS fetch slot change invalidates same_vb and same_ud");
        stream.ClearDirty();
    }

    // 5. PS material UD slot (slot 0) -> invalidates same_pipeline completely.
    {
        const u32 new_ps_mat = 0xBBBB0001u;
        ApplyHookWriteRegRange(view, 0x2C0Cu + 0u, 1u, &new_ps_mat);
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(!d.same_pipeline && !d.same_dynamic && !d.same_vb && !d.same_ud,
              "PS material slot change invalidates same_pipeline");
        stream.ClearDirty();
    }

    // 6. Dynamic reg change (DB_DEPTH_CONTROL 0xA200) -> same_pipeline stays true; same_dynamic &
    //    same_vb become false.
    {
        const u32 new_depth = 0x00000003u;
        ApplyHookWriteRegRange(view, 0xA200u, 1u, &new_depth);
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(d.same_pipeline && !d.same_dynamic && !d.same_vb,
              "dynamic reg write keeps same_pipeline and invalidates same_dynamic/same_vb");
        prev.dynamic_version = stream.dynamic_version;
        stream.ClearDirty();
    }

    // 7. Static reg change (CB_BLEND0_CONTROL 0xA1E0) -> invalidates same_pipeline.
    {
        const u32 new_blend = 0x12340009u;
        ApplyHookWriteRegRange(view, 0xA1E0u, 1u, &new_blend);
        const auto d = EvaluateDirtyFastPath(prev, make_live());
        Check(!d.same_pipeline, "static reg write invalidates same_pipeline");
        prev.static_regs_version = stream.static_regs_version;
        stream.ClearDirty();
    }

    // 8. SRT ChunkEpoch invalidation -> invalidates same_pipeline.
    {
        auto live = make_live();
        live.srt_stamps_hold = false;
        const auto d = EvaluateDirtyFastPath(prev, live);
        Check(!d.same_pipeline, "SRT ChunkEpoch invalidation invalidates same_pipeline");
    }

    // 9. ClearState / span close / gap fallback / epoch change / indirect -> all invalidate.
    {
        auto live_span_closed = make_live();
        live_span_closed.span_open = false;
        Check(!EvaluateDirtyFastPath(prev, live_span_closed).same_pipeline,
              "span close invalidates fastpath");

        auto live_dir = make_live();
        live_dir.directory_generation = prev.directory_generation + 1u;
        Check(!EvaluateDirtyFastPath(prev, live_dir).same_pipeline,
              "directory_generation change invalidates fastpath");

        auto live_env = make_live();
        live_env.pass_env_seq = prev.pass_env_seq + 1u;
        Check(!EvaluateDirtyFastPath(prev, live_env).same_pipeline,
              "pass_env_seq change invalidates fastpath");

        auto live_ind = make_live();
        live_ind.is_indirect = true;
        Check(!EvaluateDirtyFastPath(prev, live_ind).same_pipeline,
              "indirect draw bypasses fastpath");

        DirtyFastPathKey gap_invalid = prev;
        gap_invalid.valid = false;
        Check(!EvaluateDirtyFastPath(gap_invalid, make_live()).same_pipeline,
              "gap fallback (prev.valid=false) invalidates fastpath");

        stream.MarkAllDirty();
        Check(!EvaluateDirtyFastPath(prev, make_live()).same_pipeline,
              "ClearState (kAll dirty) invalidates fastpath");
    }

    // 10. Material-independent fast path (unambiguous template in Directory):
    //     PS material UD slot change or SRT invalidation keeps same_pipeline/same_dynamic/same_vb
    //     while setting same_material=false & same_ud=false; directory_generation bump invalidates.
    {
        stream.ClearDirty();
        DirtyFastPathKey indep = prev;
        indep.material_independent = true;

        // 10a. PS material UD slot (slot 0) dirty -> same_pipeline, same_dynamic, same_vb hold;
        //      same_material and same_ud are false.
        const u32 new_ps_mat = 0xCCCC0001u;
        ApplyHookWriteRegRange(view, 0x2C0Cu + 0u, 1u, &new_ps_mat);
        {
            const auto d = EvaluateDirtyFastPath(indep, make_live());
            Check(d.same_pipeline && !d.same_material && d.same_dynamic && d.same_vb && !d.same_ud,
                  "material_independent: PS material UD change keeps pipe/dyn/vb, drops mat/ud");
        }

        // 10b. VS fetch slot + PS material slot -> same_pipeline & same_dynamic hold; same_vb drops.
        const u32 new_vb_tbl[2] = {0xDDDD0001u, 0x00000002u};
        ApplyHookWriteRegRange(view, 0x2C4Cu + 4u, 2u, new_vb_tbl);
        {
            const auto d = EvaluateDirtyFastPath(indep, make_live());
            Check(d.same_pipeline && !d.same_material && d.same_dynamic && !d.same_vb && !d.same_ud,
                  "material_independent: VS fetch + PS mat keeps pipe/dyn, drops mat/vb/ud");
        }
        stream.ClearDirty();

        // 10c. SRT ChunkEpoch invalidation -> same_pipeline/same_dynamic/same_vb hold, mat/ud drop.
        {
            auto live = make_live();
            live.srt_stamps_hold = false;
            const auto d = EvaluateDirtyFastPath(indep, live);
            Check(d.same_pipeline && !d.same_material && d.same_dynamic && d.same_vb && !d.same_ud,
                  "material_independent: SRT epoch change keeps pipe/dyn/vb, drops mat/ud");
        }

        // 10d. Fetch table stamp invalidated -> same_vb drops while pipe/mat/dyn hold.
        {
            auto live = make_live();
            live.fetch_table_stamps_hold = false;
            const auto d = EvaluateDirtyFastPath(indep, live);
            Check(d.same_pipeline && d.same_material && d.same_dynamic && !d.same_vb && d.same_ud,
                  "fetch_table_stamps_hold=false invalidates same_vb");
        }

        // 10e. directory_generation bump (pair became ambiguous) -> full invalidation.
        {
            auto live = make_live();
            live.directory_generation = indep.directory_generation + 1u;
            const auto d = EvaluateDirtyFastPath(indep, live);
            Check(!d.same_pipeline && !d.same_material && !d.same_dynamic && !d.same_vb &&
                      !d.same_ud,
                  "material_independent: directory_generation bump invalidates all fast paths");
        }
    }

    SetDirtyFastPathForTest(-1);
}

void TestSpanDeltaTrackerBitsetFinalizeEquivalence() {
    SpanDeltaTracker delta{};
    auto run_case = [&](const char* label,
                        const std::vector<std::pair<u32, u32>>& writes) {
        delta.Clear();
        for (const auto& [w, v] : writes) {
            delta.RecordWrite(w, v);
        }
        delta.CommitDraw();

        std::vector<std::pair<u32, u32>> fast_out{};
        std::vector<std::pair<u32, u32>> slow_out{};
        bool ib1 = false, it1 = false, ni1 = false, th1 = false;
        bool ib2 = false, it2 = false, ni2 = false, th2 = false;
        u64 ibv1 = 0, ibv2 = 0;
        u32 itv1 = 0, itv2 = 0, niv1 = 0, niv2 = 0;
        delta.Finalize(fast_out, ib1, ibv1, it1, itv1, ni1, niv1, th1, true);
        delta.Finalize(slow_out, ib2, ibv2, it2, itv2, ni2, niv2, th2, false);
        Check(fast_out == slow_out, label);
    };

    // Out-of-order writes across all 5 compact banks + heavy duplicate overwrites (latest wins).
    run_case("SpanDeltaTracker bitset Finalize matches stable_sort across all banks with dups",
             {
                 {0xC24Du, 1u},
                 {0x2C4Cu, 0x1111u},
                 {0xA200u, 0xAAAAu},
                 {0x2C0Cu, 0x2222u},
                 {0x2E04u, 0x3333u},
                 {0xC002u, 0x4444u},
                 {0x2C4Cu, 0x5555u}, // overwrite VS UD 0
                 {0xA200u, 0xBBBBu}, // overwrite DB_DEPTH_CONTROL
                 {0xC24Du, 7u},      // overwrite VGT_NUM_INSTANCES
                 {0x2C4Du, 0x6666u},
                 {0x2C4Cu, 0x7777u}, // overwrite VS UD 0 again
             });

    // Interleaved unmapped PM4 hole words + compact words (sorted ascending merge).
    run_case("SpanDeltaTracker bitset Finalize merges hole words in ascending order",
             {
                 {0xA200u, 0x10u},
                 {0x0100u, 0x20u}, // low hole before 0x2C00
                 {0x5000u, 0x30u}, // mid hole between 0x2E7F and 0xA000
                 {0x2C0Cu, 0x40u},
                 {0x5000u, 0x31u}, // overwrite mid hole
                 {0xB000u, 0x50u}, // hole between 0xA3BF and 0xC000
                 {0xC24Du, 0x60u},
                 {0xD000u, 0x70u}, // high hole after 0xC27F
             });

    // Subsequent smaller span on the same tracker instance verifies dirty_bits_ was cleared.
    run_case("SpanDeltaTracker bitset Finalize leaves no stale dirty bits across spans",
             {
                 {0x2C10u, 0xCAFEu},
             });
}

void TestDirectoryIsMaterialIndependent() {
    Shutdown();
    Initialize();

    const u64 vs1 = 0x10000100ull;
    const u64 ps1 = 0x20000100ull;
    Check(!IsMaterialIndependent(vs1, ps1), "unknown (vs, ps) is not material-independent");

    auto make_pipe = [](u64 vs, u64 ps, u64 static_hash, u64 witness, bool witness_valid,
                        std::vector<u32> ps_specs = {}) {
        auto p = std::make_unique<PublishedPipeline>();
        p->eligible = true;
        p->vs_pgm_addr = vs;
        p->ps_pgm_addr = ps;
        p->static_regs_hash = static_hash;
        p->plain_static_hash = static_hash;
        p->witness = witness;
        p->witness_valid = witness_valid;
        p->ps_ready_spec_keys = std::move(ps_specs);
        return p;
    };

    PublishPipeline(make_pipe(vs1, ps1, 0x1111ull, 0xABCDull, true, {10u, 20u}));
    const PublishedPipeline* const p1 = FindPipeline(vs1, ps1, 0x1111ull, 0ull, false, 0, 0, 0, 0xABCDull);
    Check(p1 != nullptr, "first pipeline published");
    Check(IsTemplateUnambiguous(vs1, ps1, p1), "single variant is template-unambiguous");
    Check(IsMaterialIndependent(vs1, ps1), "single variant is material-independent");

    // Second static/pass variant with the SAME material signature: ambiguous template, still
    // material-independent!
    PublishPipeline(make_pipe(vs1, ps1, 0x2222ull, 0xABCDull, true, {10u, 20u}));
    Check(!IsTemplateUnambiguous(vs1, ps1, p1),
          "second static variant makes template ambiguous");
    Check(IsMaterialIndependent(vs1, ps1),
          "second static variant with same material signature stays material-independent");

    // Third variant with a DIFFERENT witness: bumps DirectoryGeneration and clears
    // material independence.
    const u64 gen_before = DirectoryGeneration();
    PublishPipeline(make_pipe(vs1, ps1, 0x3333ull, 0xDEADull, true, {10u, 20u}));
    Check(DirectoryGeneration() > gen_before, "new material variant bumps DirectoryGeneration");
    Check(!IsMaterialIndependent(vs1, ps1),
          "different witness clears IsMaterialIndependent");

    // Second shader pair: differing only in ps_ready_spec_keys also clears material independence.
    const u64 vs2 = 0x10000200ull;
    const u64 ps2 = 0x20000200ull;
    PublishPipeline(make_pipe(vs2, ps2, 0x4444ull, 0ull, false, {1u}));
    Check(IsMaterialIndependent(vs2, ps2), "pair2 single variant is material-independent");
    PublishPipeline(make_pipe(vs2, ps2, 0x5555ull, 0ull, false, {2u}));
    Check(!IsMaterialIndependent(vs2, ps2),
          "different ps_ready_spec_keys clears IsMaterialIndependent");

    Shutdown();
}

void TestDirtyFastPathDmatAndPipeMru() {
    // Part A: Fix 2 — redundant kPrograms / kStaticRegs do not trigger DirtyMaterialMask when
    // static_regs_version and programs/fetch match; kPassTargets / kAuxUd still invalidate.
    {
        DirtyFastPathKey prev{};
        prev.valid = true;
        prev.self_contained = true;
        prev.stream_serial = 11u;
        prev.pass_env_seq = 22u;
        prev.directory_generation = 33u;
        prev.static_regs_version = 44u;
        prev.dynamic_version = 55u;
        prev.vs = 0x1000ull;
        prev.ps = 0x2000ull;
        prev.fetch_addr = 0x3000ull;
        prev.vs_material_mask = 0u;
        prev.ps_material_mask = 0u;
        prev.fetch_ud_mask = 0u;
        prev.material_independent = true;

        auto make_live = [&]() {
            DirtyFastPathLive live{};
            live.enabled = true;
            live.span_open = true;
            live.any_draw = true;
            live.res_epoch_match = true;
            live.res_tags_valid = true;
            live.srt_stamps_hold = true;
            live.fetch_table_stamps_hold = true;
            live.self_contained = true;
            live.stream_serial = prev.stream_serial;
            live.pass_env_seq = prev.pass_env_seq;
            live.directory_generation = prev.directory_generation;
            live.static_regs_version = prev.static_regs_version;
            live.dynamic_version = prev.dynamic_version;
            live.vs = prev.vs;
            live.ps = prev.ps;
            live.fetch_addr = prev.fetch_addr;
            live.dirty_flags = DirtyFlags::kNone;
            live.dirty_vs_ud_slots = 0u;
            live.dirty_ps_ud_slots = 0u;
            return live;
        };

        {
            auto live = make_live();
            live.dirty_flags = DirtyFlags::kPrograms | DirtyFlags::kStaticRegs;
            const auto d = EvaluateDirtyFastPath(prev, live);
            Check(d.same_pipeline && d.same_material && d.same_dynamic,
                  "dmat fix: redundant kPrograms|kStaticRegs keeps fastpath hit when versions match");
        }
        {
            auto live = make_live();
            live.dirty_flags = DirtyFlags::kPassTargets;
            const auto d = EvaluateDirtyFastPath(prev, live);
            Check(!d.same_pipeline && d.miss == DirtyFastPathMiss::DirtyMaterialMask,
                  "dmat fix: kPassTargets still invalidates with DirtyMaterialMask");
        }
        {
            auto live = make_live();
            live.dirty_flags = DirtyFlags::kAuxUd;
            const auto d = EvaluateDirtyFastPath(prev, live);
            Check(!d.same_pipeline && d.miss == DirtyFastPathMiss::DirtyMaterialMask,
                  "dmat fix: kAuxUd still invalidates with DirtyMaterialMask");
        }
        {
            auto live = make_live();
            live.motion_class = 1u; // Static vs prev Plain (0)
            const auto d = EvaluateDirtyFastPath(prev, live);
            Check(!d.same_pipeline && d.miss == DirtyFastPathMiss::ProgramOrFetch,
                  "motion_class mismatch invalidates EvaluateDirtyFastPath");
        }
        {
            // Speculative same_pipeline with changed PS material UD: hits same_pipeline with
            // same_material=false so RegisterDrawReadyResources validates expected_spec_keys
            // (and falls back to Directory::Lookup on spec mismatch).
            DirtyFastPathKey spec = prev;
            spec.ps_material_mask = 0x1u;
            spec.motion_class = 1u;
            spec.material_independent = true;
            auto live = make_live();
            live.motion_class = 1u;
            live.dirty_flags = DirtyFlags::kPsUd;
            live.dirty_ps_ud_slots = 0x1u;
            const auto d = EvaluateDirtyFastPath(spec, live);
            Check(d.same_pipeline && !d.same_material,
                  "speculative same_pipeline hits when motion_class matches and material changes");
        }
    }

    // Part B: Fix 3 — non_program_static_version + 16-entry PipeMruCache across A -> B -> A -> B
    // shader switches and invalidation on non-program static register changes.
    {
        DcbStream stream{};
        stream.serial = 99u;
        HookDirectStateView view{
            stream.shadow,
            stream.known,
            stream.written_snapshot_words,
            stream.seed_version,
            stream.static_regs_version,
            stream.dynamic_version,
            stream.clear_state_seen,
            stream.predicated,
            nullptr,
            &stream.dirty_flags,
            &stream.dirty_vs_ud_slots,
            &stream.dirty_ps_ud_slots,
            &stream.dirty_lines,
            &stream.non_program_static_version,
            &stream.shader_reg_override_mask,
        };
        ApplyHookClearState(view);

        // Two shaders with distinct shader-owned static regs (PA_CL_VS_OUT_CNTL, DB_SHADER_CONTROL,
        // CB_SHADER_MASK, etc.).
        const u32 vsA[7] = {0x100u, 0u, 0x11u, 0x22u, 0x1u, 0x4u, 0x10u};
        const u32 psA[12] = {0x200u, 0u, 0x33u, 0x44u, 0x0u, 0x4u, 0x1u, 0x1u, 0x1u, 0x0u, 0x10u, 0xFu};
        const u32 vsB[7] = {0x300u, 0u, 0x55u, 0x66u, 0x2u, 0x5u, 0x20u};
        const u32 psB[12] = {0x400u, 0u, 0x77u, 0x88u, 0x1u, 0x9u, 0x2u, 0x2u, 0x2u, 0x1u, 0x30u, 0xFFu};

        ApplyHookSetVsShader(view, vsA, 0u, false);
        ApplyHookSetPsShader(view, psA, false, false);
        const u64 sver_a1 = stream.static_regs_version;
        const u64 npver_a1 = stream.non_program_static_version;

        PublishedPipeline pubA{};
        PublishedPipeline pubB{};
        PipeMruCache mru{};
        auto make_key = [&](u64 vs, u64 ps) {
            return PipeMruLookupKey{
                .vs = vs,
                .ps = ps,
                .fetch_addr = 0x5000ull,
                .stream_serial = stream.serial,
                .pass_env_seq = 7u,
                .directory_generation = 13u,
                .non_program_static_version = stream.non_program_static_version,
                .self_contained = true,
                .instanced = false,
                .scene_mip_bias_active = false,
            };
        };
        auto insert_mru = [&](u64 vs, u64 ps, const PublishedPipeline* p) {
            mru.Insert(PipeMruEntry{
                .valid = true,
                .self_contained = true,
                .instanced = false,
                .scene_mip_bias_active = false,
                .vs = vs,
                .ps = ps,
                .fetch_addr = 0x5000ull,
                .stream_serial = stream.serial,
                .pass_env_seq = 7u,
                .directory_generation = 13u,
                .non_program_static_version = stream.non_program_static_version,
                .pub = p,
            });
        };

        const u64 vsA_addr = stream.shadow.vs_program.Address<u64>();
        const u64 psA_addr = stream.shadow.ps_program.Address<u64>();
        insert_mru(vsA_addr, psA_addr, &pubA);

        // Switch to shader B: static_regs_version MUST bump (shader-owned regs changed),
        // non_program_static_version MUST stay unchanged!
        ApplyHookSetVsShader(view, vsB, 0u, false);
        ApplyHookSetPsShader(view, psB, false, false);
        Check(stream.static_regs_version > sver_a1,
              "shader switch A->B bumped static_regs_version");
        Check(stream.non_program_static_version == npver_a1,
              "shader switch A->B kept non_program_static_version unchanged");
        const u64 vsB_addr = stream.shadow.vs_program.Address<u64>();
        const u64 psB_addr = stream.shadow.ps_program.Address<u64>();
        insert_mru(vsB_addr, psB_addr, &pubB);

        // Switch back to shader A -> PipeMruCache hits pubA!
        ApplyHookSetVsShader(view, vsA, 0u, false);
        ApplyHookSetPsShader(view, psA, false, false);
        Check(stream.non_program_static_version == npver_a1,
              "shader switch B->A kept non_program_static_version unchanged");
        const PipeMruEntry* hitA = mru.Lookup(make_key(vsA_addr, psA_addr));
        Check(hitA != nullptr && hitA->pub == &pubA, "PipeMruCache hit on A->B->A");

        // Switch back to shader B -> PipeMruCache hits pubB!
        ApplyHookSetVsShader(view, vsB, 0u, false);
        ApplyHookSetPsShader(view, psB, false, false);
        const PipeMruEntry* hitB = mru.Lookup(make_key(vsB_addr, psB_addr));
        Check(hitB != nullptr && hitB->pub == &pubB, "PipeMruCache hit on A->B->A->B");

        // Distinct motion_class for the same (vs, ps, fetch_addr) misses and coexists cleanly!
        {
            auto k_static = make_key(vsB_addr, psB_addr);
            k_static.motion_class = 1u;
            Check(mru.Lookup(k_static) == nullptr,
                  "PipeMruCache misses when motion_class differs");
            PublishedPipeline pubB_static{};
            mru.Insert(PipeMruEntry{
                .valid = true,
                .self_contained = true,
                .instanced = false,
                .scene_mip_bias_active = false,
                .motion_class = 1u,
                .vs = vsB_addr,
                .ps = psB_addr,
                .fetch_addr = 0x5000ull,
                .stream_serial = stream.serial,
                .pass_env_seq = 7u,
                .directory_generation = 13u,
                .non_program_static_version = stream.non_program_static_version,
                .pub = &pubB_static,
            });
            const PipeMruEntry* hitB_static = mru.Lookup(k_static);
            Check(hitB_static != nullptr && hitB_static->pub == &pubB_static,
                  "PipeMruCache hits motion_class=Static variant");
            const PipeMruEntry* hitB_plain = mru.Lookup(make_key(vsB_addr, psB_addr));
            Check(hitB_plain != nullptr && hitB_plain->pub == &pubB,
                  "PipeMruCache preserves motion_class=Plain variant alongside Static");
        }

        // Sliced DCB motion coexistence: Static and Dynamic effective_motion_class variants share
        // the same pre-seed motion_class=0 on a sliced stream; predicate Lookup selects the exact
        // live classified variant and returns nullptr (clean slow-path fallback) on mismatch.
        {
            PipeMruCache sliced_mru{};
            PublishedPipeline pub_static{};
            PublishedPipeline pub_dyn{};
            ProgramWitness vs_w{};
            vs_w.valid = true;
            auto make_sliced_key = [&]() {
                return PipeMruLookupKey{
                    .vs = vsA_addr,
                    .ps = psA_addr,
                    .fetch_addr = 0x5000ull,
                    .stream_serial = stream.serial,
                    .pass_env_seq = 7u,
                    .directory_generation = 13u,
                    .non_program_static_version = stream.non_program_static_version,
                    .motion_class = 0u,
                    .self_contained = false,
                    .instanced = false,
                    .scene_mip_bias_active = false,
                };
            };
            sliced_mru.Insert(PipeMruEntry{
                .valid = true,
                .self_contained = false,
                .motion_possible_in_pass = true,
                .motion_class = 0u,
                .effective_motion_class = 1u, // Static
                .vs = vsA_addr,
                .ps = psA_addr,
                .fetch_addr = 0x5000ull,
                .stream_serial = stream.serial,
                .pass_env_seq = 7u,
                .directory_generation = 13u,
                .non_program_static_version = stream.non_program_static_version,
                .pub = &pub_static,
                .vs_witness = &vs_w,
            });
            sliced_mru.Insert(PipeMruEntry{
                .valid = true,
                .self_contained = false,
                .motion_possible_in_pass = true,
                .motion_class = 0u,
                .effective_motion_class = 2u, // Dynamic
                .vs = vsA_addr,
                .ps = psA_addr,
                .fetch_addr = 0x5000ull,
                .stream_serial = stream.serial,
                .pass_env_seq = 7u,
                .directory_generation = 13u,
                .non_program_static_version = stream.non_program_static_version,
                .pub = &pub_dyn,
                .vs_witness = &vs_w,
            });
            const auto lookup_for_mc = [&](u8 live_mc) {
                return sliced_mru.Lookup(make_sliced_key(), [&](const PipeMruEntry& e) noexcept {
                    return e.vs_witness != nullptr && e.vs_witness->valid &&
                           e.effective_motion_class == live_mc;
                });
            };
            const PipeMruEntry* h_static = lookup_for_mc(1u);
            const PipeMruEntry* h_dyn = lookup_for_mc(2u);
            const PipeMruEntry* h_plain = lookup_for_mc(0u);
            Check(h_static != nullptr && h_static->pub == &pub_static,
                  "sliced motion PipeMru hits Static variant via predicate");
            Check(h_dyn != nullptr && h_dyn->pub == &pub_dyn,
                  "sliced motion PipeMru hits Dynamic variant via predicate");
            Check(h_plain == nullptr,
                  "sliced motion PipeMru returns nullptr (slow-path fallback) on unmatched class");
        }

        // Changing a non-program static reg (CB_BLEND0_CONTROL 0xA1E0) bumps
        // non_program_static_version and invalidates PipeMruCache lookups.
        ApplyHookWriteReg(view, 0xA1E0u, 0x40010001u);
        Check(stream.non_program_static_version > npver_a1,
              "CB_BLEND0_CONTROL change bumped non_program_static_version");
        Check(mru.Lookup(make_key(vsB_addr, psB_addr)) == nullptr,
              "PipeMruCache misses after CB_BLEND0_CONTROL change");

        // Manual override of a PS shader-owned reg (DB_SHADER_CONTROL 0xA203) sets override bit
        // and bumps non_program_static_version; the next setPsShader ALSO bumps it and clears bit.
        const u64 npver_before_ov = stream.non_program_static_version;
        ApplyHookWriteReg(view, 0xA203u, 0x99u);
        const u64 npver_after_ov = stream.non_program_static_version;
        Check(npver_after_ov > npver_before_ov,
              "manual DB_SHADER_CONTROL write bumped non_program_static_version");
        Check((stream.shader_reg_override_mask & 2u) != 0u,
              "manual DB_SHADER_CONTROL write set PS override bit");
        ApplyHookSetPsShader(view, psA, false, false);
        const u64 npver_after_restore = stream.non_program_static_version;
        Check(npver_after_restore > npver_after_ov,
              "setPsShader after manual override bumped non_program_static_version");
        Check((stream.shader_reg_override_mask & 2u) == 0u,
              "setPsShader cleared PS override bit");
        ApplyHookSetPsShader(view, psB, false, false);
        Check(stream.non_program_static_version == npver_after_restore,
              "subsequent setPsShader after override cleared keeps non_program_static_version");
    }
}

int main() {
    TestParseHookDirectModeDefaultAndRollback();
    TestDirectSettersAndVersions();
    TestGapFallbackAndVerify();
    TestRenderAndDepthTargets();
    TestResetCursorAndMixedGapSync();
    TestChunkRolloverSync();
    TestResetOnSubmitClearsKnownAndExpectedNext();
    TestUpdateShaderPreservesContextRegs();
    TestUserDataRegionAndShaderPacketBytes();
    TestShadowLostOnUncoveredGapAndClearStateRecovery();
    TestDirtyFlagsPropagationOnStateView();
    TestHookDirectDrawIndexInlineAndRollover();
    TestStage1InitStateBitExact();
    TestStage1DirectHleShadersTagsAndDraws();
    TestHotpathOptStaticsAndBatchWrite();
    TestDirtyFastPathHitsAndInvalidations();
    TestSpanDeltaTrackerBitsetFinalizeEquivalence();
    TestDirectoryIsMaterialIndependent();
    TestDirtyFastPathDmatAndPipeMru();
    std::printf("PASS: game-vk-hook-direct-test\n");
    return 0;
}

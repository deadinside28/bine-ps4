// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Task 2 unit test: CompactRegs (7 KiB / 28 subpages), derived dirty/delta/known/span structures,
// and the three HOOK_DIRECT=1 fixes (no dead HookDirectStream allocation, draw deduplication,
// and no-op RT/DB span preservation).

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "cp/command_processor.h"
#include "gnm_lib/bbport_gnm_dcb_replace.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/gnm_hle_direct_state.h"
#include "shim/fast_entry_hook.h"
#include "cp/cp_packets.h"
#include "gcn/regs.h"
#include "platform/ps4_core_api.h"
#include "render/dynamic_state_epoch.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_hook_direct.h"
#include "render/game_vk_recorder.h"
#include "render/game_vk_stream.h"
#include "shim/bb_env.h"

namespace GVK = Vulkan::GameVkDirect;

namespace {

int g_checks = 0;

constexpr u32 MakeType3Hdr(BbCp::Op op, u32 body_words) noexcept {
    return 0xC0000000u | ((body_words - 1u) << 16) | (static_cast<u32>(op) << 8);
}

void Check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [check #%d]: %s\n", g_checks, msg);
        std::abort();
    }
}

struct FakeGuestDcb {
    std::vector<u32> buf;
    alignas(16) u8 dcb_mem[128]{};

    explicit FakeGuestDcb(size_t dwords = 512) : buf(dwords, 0u) {
        ResetPointers();
    }

    u64 Ptr() const noexcept { return reinterpret_cast<u64>(dcb_mem); }
    u64 Begin() const noexcept { return reinterpret_cast<u64>(buf.data()); }
    u64 End() const noexcept { return reinterpret_cast<u64>(buf.data() + buf.size()); }

    u64 CmdPtr() const noexcept {
        u64 v = 0;
        std::memcpy(&v, dcb_mem + 0x10, sizeof(v));
        return v;
    }

    void SetCmdPtr(u64 p) noexcept {
        std::memcpy(dcb_mem + 0x10, &p, sizeof(p));
    }

    void ResetPointers() noexcept {
        const u64 b = Begin();
        const u64 e = End();
        std::memcpy(dcb_mem + 0x00, &b, sizeof(b)); // beginptr (+0x00)
        std::memcpy(dcb_mem + 0x08, &e, sizeof(e)); // endptr   (+0x08)
        std::memcpy(dcb_mem + 0x10, &b, sizeof(b)); // cmdptr   (+0x10)
    }
};

// 1. Check sizeof(Gcn::Regs) <= 8192 (7168 B = 29.7x compression vs 212 992 B) and derived sizes.
void TestCompactRegsFootprint() {
    static_assert(sizeof(Gcn::Regs) <= 8192);
    static_assert(sizeof(Gcn::Regs) == 7168);
    static_assert(Gcn::Regs::NumRegs == 0xD000u);
    static_assert(Gcn::Regs::CompactNumWords == 1792u);
    static_assert(sizeof(Gcn::RegDirty::blocks) == 16);

    constexpr size_t kOldRegsBytes = 0xD000ull * sizeof(u32); // 212 992 B
    Check(sizeof(Gcn::Regs) == 7168u, "sizeof(Gcn::Regs) == 7168 bytes");
    Check(kOldRegsBytes / sizeof(Gcn::Regs) >= 27u, "compression ratio >= 27x (29.7x)");
    Check(sizeof(GVK::CompactKnownMask) == 224u, "CompactKnownMask is 224 bytes (28 x u64)");
    Check(sizeof(GVK::kRegDirtyInfoTable) == 7168u, "kRegDirtyInfoTable is 7168 bytes");
}

// 2. Full bijection / zero-aliasing across all named registers in all banks + hole isolation.
void TestBijectionAndHoleIsolation() {
    std::vector<u32> active_pm4_words;
    active_pm4_words.reserve(1728);

    // SH Graphics: ps_program..ls_program (0x2C00..0x2D7F)
    for (u32 w = 0x2C00u; w <= 0x2D7Fu; ++w) {
        active_pm4_words.push_back(w);
    }
    // SH Compute: cs_program (0x2E00..0x2E7F)
    for (u32 w = 0x2E00u; w <= 0x2E7Fu; ++w) {
        active_pm4_words.push_back(w);
    }
    // Full Context bank (0xA000..0xA38F, and up to 0xA3BF)
    for (u32 w = 0xA000u; w <= 0xA3BFu; ++w) {
        active_pm4_words.push_back(w);
    }
    // Uconfig Low (0xC000..0xC07F, incl. cp_strmout_cntl 0xC03F)
    for (u32 w = 0xC000u; w <= 0xC07Fu; ++w) {
        active_pm4_words.push_back(w);
    }
    // Uconfig VGT (0xC200..0xC27F, incl. primitive_type 0xC242, num_indices 0xC24C,
    // num_instances 0xC24D, vgt_tf_memory_base 0xC250..0xC251)
    for (u32 w = 0xC200u; w <= 0xC27Fu; ++w) {
        active_pm4_words.push_back(w);
    }

    Check(active_pm4_words.size() == 1728u, "exact 1728 active PM4 register words");

    std::array<u32, Gcn::Regs::CompactNumWords> seen_owner{};
    seen_owner.fill(~0u);
    for (u32 pm4 : active_pm4_words) {
        const u32 c_idx = Gcn::CompactRegIndex(pm4);
        Check(c_idx >= Gcn::kCompactShGfxBase && c_idx < Gcn::Regs::CompactNumWords,
              "active PM4 word maps to non-sink compact slot");
        Check(seen_owner[c_idx] == ~0u, "zero compact index aliasing between active PM4 words");
        seen_owner[c_idx] = pm4;
        Check(Gcn::CompactWordToPm4(c_idx) == pm4, "CompactWordToPm4(CompactRegIndex(w)) == w");
    }

    // Write unique values to every active register and verify named union fields + readback.
    Gcn::Regs regs{};
    for (u32 pm4 : active_pm4_words) {
        regs.reg_array[pm4] = 0xA5000000u ^ (pm4 * 0x9E3779B1u);
    }

    // Verify named members across all 5 active regions match their PM4 slots.
    Check(Gcn::RegWord(regs, regs.ps_program) == 0x2C08u, "RegWord ps_program");
    Check(Gcn::RegWord(regs, regs.vs_program) == 0x2C48u, "RegWord vs_program");
    Check(Gcn::RegWord(regs, regs.gs_program) == 0x2C88u, "RegWord gs_program");
    Check(Gcn::RegWord(regs, regs.es_program) == 0x2CC8u, "RegWord es_program");
    Check(Gcn::RegWord(regs, regs.hs_program) == 0x2D08u, "RegWord hs_program");
    Check(Gcn::RegWord(regs, regs.ls_program) == 0x2D48u, "RegWord ls_program");
    Check(Gcn::RegWord(regs, regs.cs_program) == 0x2E00u, "RegWord cs_program");
    Check(Gcn::RegWord(regs, regs.depth_render_control) == 0xA000u, "RegWord depth_render_control");
    Check(Gcn::RegWord(regs, regs.color_buffers[7]) == 0xA381u, "RegWord color_buffers[7]");
    Check(Gcn::RegWord(regs, regs.cp_strmout_cntl) == 0xC03Fu, "RegWord cp_strmout_cntl");
    Check(Gcn::RegWord(regs, regs.primitive_type) == 0xC242u, "RegWord primitive_type");
    Check(Gcn::RegWord(regs, regs.num_indices) == 0xC24Cu, "RegWord num_indices");
    Check(Gcn::RegWord(regs, regs.num_instances) == 0xC24Du, "RegWord num_instances");
    Check(Gcn::RegWord(regs, regs.vgt_tf_memory_base) == 0xC250u, "RegWord vgt_tf_memory_base");

    // Write garbage into unimplemented holes (including holes sharing the same `word & 63` offset
    // as real registers!) and verify zero corruption of active registers and 0 on const hole reads.
    constexpr u32 kHoles[] = {0x0000u, 0x0100u, 0x2008u, 0x5000u, 0x9FFFu,
                              0xA3DFu, 0xB123u, 0xC142u, 0xCF00u, 0xCFFFu};
    for (u32 hole : kHoles) {
        Check(Gcn::CompactRegIndex(hole) < Gcn::kCompactShGfxBase, "hole maps to sink subpage");
        regs.reg_array[hole] = 0xDEADBEEFu;
    }

    const Gcn::Regs& const_regs = regs;
    for (u32 other_hole : {0x0040u, 0x0100u, 0x5000u, 0xB123u, 0xCF00u, 0xCFFFu}) {
        Check(const_regs.reg_array[other_hole] == 0u,
              "const_regs.reg_array[hole] always reads back 0");
        Check(const_regs.ReadPm4(other_hole) == 0u, "ReadPm4(hole) always returns 0");
    }
    for (u32 pm4 : active_pm4_words) {
        const u32 expected = 0xA5000000u ^ (pm4 * 0x9E3779B1u);
        Check(const_regs.reg_array[pm4] == expected,
              "hole writes never corrupt any active register");
    }
}

// 3. Cross-subpage WritePm4Range, SetDefaults(), RegDirty, RegDelta::Capture/Apply, SpanDeltaTracker.
void TestCrossSubpageWriteDirtyDeltaAndSpanTracker() {
    Gcn::Regs range_regs{};
    Gcn::Regs scalar_regs{};
    range_regs.SetDefaults();
    scalar_regs.SetDefaults();

    // Check key CLEAR_STATE defaults.
    Check(range_regs.reg_array[0xA00Du] == 0x40004000u, "SetDefaults PA_SC_SCREEN_SCISSOR_BR");
    Check(range_regs.reg_array[0xA204u] == 0x00090000u, "SetDefaults PA_CL_CLIP_CNTL");
    Check(range_regs.reg_array[0xA317u] == 0x00000010u, "SetDefaults VGT_OUT_DEALLOC_CNTL");

    // Cross 64-dword subpage boundary 0xA03E..0xA043 (crosses 0xA03F -> 0xA040).
    const u32 cross_vals[6] = {0x11110001u, 0x22220002u, 0x33330003u,
                               0x44440004u, 0x55550005u, 0x66660006u};
    range_regs.WritePm4Range(0xA03Eu, cross_vals, 6u);
    for (u32 i = 0; i < 6u; ++i) {
        scalar_regs.reg_array[0xA03Eu + i] = cross_vals[i];
    }
    // Also test crossing from an unmapped hole into an active subpage (0x9FFE..0xA002).
    const u32 edge_vals[5] = {0xBAD00001u, 0xBAD00002u, 0xCAFE0000u, 0xCAFE0001u, 0xCAFE0002u};
    range_regs.WritePm4Range(0x9FFEu, edge_vals, 5u);
    for (u32 i = 0; i < 5u; ++i) {
        scalar_regs.reg_array[0x9FFEu + i] = edge_vals[i];
    }
    Check(range_regs.reg_array == scalar_regs.reg_array,
          "WritePm4Range across 64-dw subpage & hole boundaries matches word-by-word writes");

    // RegDirty + RegDelta::Capture/Apply + ResetRegs.
    Gcn::RegDirty dirty{};
    Gcn::RegTouched touched{};
    touched.all = false;
    dirty.Mark(0xA03Eu, 6u);
    touched.Mark(0xA03Eu, 6u);
    dirty.Mark(0x9FFEu, 5u);
    touched.Mark(0x9FFEu, 5u);
    dirty.MarkField(range_regs, range_regs.primitive_type);
    touched.marks.MarkField(range_regs, range_regs.primitive_type);
    range_regs.primitive_type = Gcn::PrimitiveType::TriangleStrip;

    Gcn::RegDelta delta{};
    delta.Capture(range_regs, dirty);
    Gcn::Regs applied{};
    applied.SetDefaults();
    delta.Apply(applied);
    Check(applied.reg_array == range_regs.reg_array, "RegDelta::Capture/Apply bit-exact");

    Gcn::ResetRegs(range_regs, touched);
    Gcn::Regs fresh_defaults{};
    fresh_defaults.SetDefaults();
    Check(range_regs.reg_array == fresh_defaults.reg_array,
          "ResetRegs restores touched 64B cache lines to exact CLEAR_STATE defaults");

    // DcbStream dirty_lines differential CloneShadowFrom & ResetShadowToDefaults.
    GVK::DcbStream s1{};
    s1.shadow.SetDefaults();
    s1.dirty_lines = {0ull, 0ull};
    s1.dirty_lines_tracked = true;
    s1.shadow.reg_array[0x2C48u] = 0x00801234u;
    s1.MarkDirtyPm4Range(0x2C48u, 1u);
    s1.shadow.reg_array[0xA318u] = 0x00102000u;
    s1.MarkDirtyPm4Range(0xA318u, 1u);

    GVK::DcbStream s2{};
    s2.shadow.SetDefaults();
    s2.dirty_lines = {0ull, 0ull};
    s2.dirty_lines_tracked = true;
    s2.shadow.reg_array[0xC242u] = 6u;
    s2.MarkDirtyPm4Range(0xC242u, 1u);
    s2.CloneShadowFrom(s1);
    Check(s2.shadow.reg_array == s1.shadow.reg_array,
          "DcbStream::CloneShadowFrom copies dirty lines and restores stale lines");
    s2.ResetShadowToDefaults();
    Check(s2.shadow.reg_array == fresh_defaults.reg_array,
          "DcbStream::ResetShadowToDefaults restores dirty 64B lines");

    // SpanDeltaTracker fast vs slow Finalize (including unmapped hole words).
    GVK::SpanDeltaTracker tracker{};
    tracker.RecordWrite(0xA318u, 1u);
    tracker.RecordWrite(0x2C08u, 0x100u);
    tracker.RecordWrite(0xA318u, 2u);
    tracker.RecordWrite(0x5000u, 0xAAAAu);
    tracker.RecordWrite(Gcn::Regs::NumRegs - 1u, 0x5A5Au);
    tracker.RecordWrite(0x5000u, 0xBBBBu);
    tracker.CommitDraw();

    std::vector<std::pair<u32, u32>> slow_out, fast_out;
    bool ib1 = false, it1 = false, ni1 = false, th1 = false;
    bool ib2 = false, it2 = false, ni2 = false, th2 = false;
    u64 ibv1 = 0, ibv2 = 0;
    u32 itv1 = 0, itv2 = 0, niv1 = 0, niv2 = 0;
    tracker.Finalize(slow_out, ib1, ibv1, it1, itv1, ni1, niv1, th1, false);
    tracker.Finalize(fast_out, ib2, ibv2, it2, itv2, ni2, niv2, th2, true);
    Check(slow_out == fast_out && fast_out.size() == 4u,
          "SpanDeltaTracker compact fast Finalize matches slow Finalize bit-for-bit");
}

// 4. Bug #1: CloseDcbSpan does NOT allocate s.hook_direct in HookDirectOn, while Verify still works.
void TestBug1NoDeadHookDirectStreamAllocation() {
    FakeGuestDcb dcb(256);
    dcb.buf[0] = MakeType3Hdr(BbCp::Op::Nop, 1u);
    dcb.buf[1] = 0u;
    dcb.SetCmdPtr(dcb.Begin() + 8u);

    GVK::SetHookDirectModeForTest(1); // HookDirectMode::On
    GVK::ObserveDcbRange(dcb.Ptr(), dcb.Begin(), dcb.End(), dcb.CmdPtr());
    GVK::CloseDcbSpan(dcb.Ptr());
    GVK::DcbStream* s = GVK::FindThreadDcbStreamForTest(dcb.Ptr());
    Check(s != nullptr, "stream registered in HookDirectMode::On");
    Check(s->hook_direct == nullptr,
          "CloseDcbSpan in HOOK_DIRECT=1 (On) does NOT allocate dead s->hook_direct");

    // Switch to Verify mode and confirm the verifier allocates and runs cleanly.
    GVK::ResetHookDirectCountersForTest();
    GVK::SetHookDirectModeForTest(2); // HookDirectMode::Verify
    GVK::ObserveHookSetReg(dcb.Ptr(), 0u, 0xA08Eu, 0xFu, 0x1073000u);
    GVK::CloseDcbSpan(dcb.Ptr());
    Check(s->hook_direct != nullptr, "Verify mode allocates s->hook_direct on demand");
    Check(GVK::GetHookDirectStats().verify_checks >= 1u &&
              GVK::GetHookDirectStats().verify_mismatches == 0u,
          "Verify mode executes VerifyHookDirectAgainstStream with 0 mismatches");

    GVK::SetHookDirectModeForTest(-1);
}

// 5. Bug #2 (draw dedup) & Bug #3 (no-op RT/DB span preservation).
void TestBug2DrawDedupAndBug3NoopRtClose() {
    // --- Bug #2: ObserveDcbDraw (non-ready reject) + nested/shifted ObserveImportedDraw ---
    FakeGuestDcb dcb(256);
    // 3-dword SET_CONTEXT_REG prefix at +0B (e.g. libGnm modifier prefix setting CB_TARGET_MASK),
    // followed by 3-dword DRAW_INDEX_AUTO + 4-dword NOP padding at +12B (offset 3 dwords).
    dcb.buf[0] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
    dcb.buf[1] = 0x008Eu; // CB_TARGET_MASK (0xA08E)
    dcb.buf[2] = 0xFu;
    dcb.buf[3] = MakeType3Hdr(BbCp::Op::DrawIndexAuto, 2u);
    dcb.buf[4] = 4u;
    dcb.buf[5] = 2u;
    dcb.buf[6] = MakeType3Hdr(BbCp::Op::Nop, 3u);

    GVK::SetHookDirectModeForTest(1); // On
    GVK::SetHookDirectDedupDrawForTest(1);

    const u64 cmd0 = dcb.Begin();
    const u32* imported_pkt = dcb.buf.data() + 3; // cmd0 + 12 bytes (>= s.walk_cursor!)
    const u64 before_obs = GVK::GetThreadObservedDrawsForTest();
    const u64 before_nocand = GVK::GetNoCandidateRejectsForTest();

    GVK::ObserveDcbDraw(dcb.Ptr(), 1u /*drawIndexAuto*/, dcb.Begin(), dcb.End(), cmd0, 0u, 4u, 0u);
    const u64 mid_obs = GVK::GetThreadObservedDrawsForTest();
    const u64 mid_nocand = GVK::GetNoCandidateRejectsForTest();
    Check(mid_obs == before_obs + 1u, "ObserveDcbDraw counted 1 observed draw");
    Check(mid_nocand >= before_nocand, "non-ready reject counter monotonic");

    GVK::ObserveImportedDraw(imported_pkt, 1u /*DrawIndexAuto*/, 4u, 0u, 0u);
    Check(GVK::GetThreadObservedDrawsForTest() == mid_obs,
          "BB_HOOK_DIRECT_DEDUP_DRAW=1 drops duplicate ObserveImportedDraw before RecordDrawCore");
    Check(GVK::GetNoCandidateRejectsForTest() == mid_nocand,
          "no_candidate is NOT incremented a second time");
    GVK::DcbStream* dedup_stream = GVK::FindThreadDcbStreamForTest(dcb.Ptr());
    Check(dedup_stream != nullptr && dedup_stream->shadow.reg_array[0xA08Eu] == 0xFu,
          "dedup walked non-draw PM4 prefix [cmd0, ptr) into stream shadow");

    // Verify a SECOND distinct raw draw at +0B followed by imported draw at +12B is NOT dropped!
    dcb.buf[0] = MakeType3Hdr(BbCp::Op::DrawIndexAuto, 2u);
    dcb.buf[1] = 4u;
    dcb.buf[2] = 2u;
    GVK::ResetStreamCursor(*dedup_stream, dcb.Begin(), dcb.End(), cmd0);
    const u64 two_draws_obs0 = GVK::GetThreadObservedDrawsForTest();
    GVK::ObserveDcbDraw(dcb.Ptr(), 1u, dcb.Begin(), dcb.End(), cmd0, 0u, 4u, 0u);
    GVK::ObserveImportedDraw(imported_pkt, 1u, 4u, 0u, 0u);
    Check(GVK::GetThreadObservedDrawsForTest() == two_draws_obs0 + 2u,
          "two genuinely separate back-to-back draws are both observed");

    // Verify rollback `BB_HOOK_DIRECT_DEDUP_DRAW=0` restores dual observation on prefixed draw.
    dcb.buf[0] = MakeType3Hdr(BbCp::Op::Nop, 2u);
    dcb.buf[1] = 0u;
    dcb.buf[2] = 0u;
    GVK::SetHookDirectDedupDrawForTest(0);
    dcb.ResetPointers();
    GVK::ResetStreamCursor(*dedup_stream, dcb.Begin(), dcb.End(), cmd0);
    const u64 off_obs0 = GVK::GetThreadObservedDrawsForTest();
    GVK::ObserveDcbDraw(dcb.Ptr(), 1u, dcb.Begin(), dcb.End(), cmd0, 0u, 4u, 0u);
    GVK::ObserveImportedDraw(imported_pkt, 1u, 4u, 0u, 0u);
    Check(GVK::GetThreadObservedDrawsForTest() == off_obs0 + 2u,
          "BB_HOOK_DIRECT_DEDUP_DRAW=0 rollback restores dual observation");
    GVK::SetHookDirectDedupDrawForTest(-1);

    // --- Bug #3: No-op setRenderTarget / setDepthRenderTarget keeps open span alive ---
    FakeGuestDcb rt_dcb(512);
    GVK::SetHookDirectModeForTest(1); // On
    GVK::SetSkipNoopRtCloseForTest(1);

    constexpr u32 kSdk350 = 0x03500000u;
    std::array<u32, 11> rt0{};
    rt0[0] = 0x00123400u;
    rt0[1] = 0x000000FFu;
    rt0[2] = 0x00001FFFu;
    rt0[4] = 0x00000028u;
    rt0[5] = 0x00000000u;
    rt0[6] = (1080u << 16) | 1920u;

    std::array<u32, 12> db0{};
    db0[0] = 0x00000003u;
    db0[1] = 0x00000001u;
    db0[2] = 0x00200000u;
    db0[3] = 0x00210000u;
    db0[4] = 0x00200000u;
    db0[5] = 0x00210000u;
    db0[6] = (134u << 11) | 239u;
    db0[7] = 0x0001FFFFu;
    db0[8] = 0u;
    db0[9] = 0x00220000u;
    db0[10] = 0u;
    db0[11] = 1u;

    GVK::ObserveHookSetRenderTarget(rt_dcb.Ptr(), 0u, rt0.data(), kSdk350);
    rt_dcb.SetCmdPtr(rt_dcb.Begin() + 60u);
    GVK::ObserveHookSetDepthRenderTarget(rt_dcb.Ptr(), db0.data());
    rt_dcb.SetCmdPtr(rt_dcb.Begin() + 60u + 96u);

    GVK::DcbStream* rt_stream = GVK::FindThreadDcbStreamForTest(rt_dcb.Ptr());
    Check(rt_stream != nullptr, "RT stream registered");
    Check(GVK::IsNoopSetRenderTarget(*rt_stream, 0u, rt0.data(), kSdk350),
          "IsNoopSetRenderTarget true on identical known RT");
    Check(GVK::IsNoopSetDepthRenderTarget(*rt_stream, db0.data()),
          "IsNoopSetDepthRenderTarget true on identical known DB");

    GVK::OpenSyntheticSpanForTest(rt_dcb.CmdPtr());
    u32 pending_dw = 0u;
    GVK::ObserveHookSetRenderTarget(rt_dcb.Ptr(), 0u, rt0.data(), kSdk350);
    rt_dcb.SetCmdPtr(rt_dcb.CmdPtr() + 60u);
    Check(GVK::IsThreadSpanOpenForTest(&pending_dw) && pending_dw == 15u,
          "identical SetRenderTarget keeps open span open and advances pending_dwords");

    GVK::ObserveHookSetDepthRenderTarget(rt_dcb.Ptr(), db0.data());
    rt_dcb.SetCmdPtr(rt_dcb.CmdPtr() + 96u);
    Check(GVK::IsThreadSpanOpenForTest(&pending_dw) && pending_dw == 39u,
          "identical SetDepthRenderTarget keeps open span open and advances pending_dwords");

    std::array<u32, 11> rt1 = rt0;
    rt1[0] ^= 0x100u;
    Check(!GVK::IsNoopSetRenderTarget(*rt_stream, 0u, rt1.data(), kSdk350),
          "IsNoopSetRenderTarget false when RT base changes");
    GVK::ObserveHookSetRenderTarget(rt_dcb.Ptr(), 0u, rt1.data(), kSdk350);
    rt_dcb.SetCmdPtr(rt_dcb.CmdPtr() + 60u);
    Check(!GVK::IsThreadSpanOpenForTest(),
          "modified SetRenderTarget closes open span as expected");

    GVK::SetSkipNoopRtCloseForTest(0);
    GVK::OpenSyntheticSpanForTest(rt_dcb.CmdPtr());
    GVK::ObserveHookSetRenderTarget(rt_dcb.Ptr(), 0u, rt1.data(), kSdk350);
    rt_dcb.SetCmdPtr(rt_dcb.CmdPtr() + 60u);
    Check(!GVK::IsThreadSpanOpenForTest(),
          "BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE=0 rollback closes span on repeated RT");

    // Also verify end-to-end through ReplaceSetRenderTargetFast / ReplaceSetDepthRenderTargetFast
    // when BinePs4::GameVk() is populated (e.g. linked with libbbgpu.so).
    if (const auto* gvk = BinePs4::GameVk(); gvk != nullptr && gvk->enabled != nullptr) {
        BbGnmHle::SetGnmHleDirectRegsForTest(0);
        BbGnmHle::GnmHleDirectState::ResetAllForTest();
        GVK::SetSkipNoopRtCloseForTest(1);
        setenv("BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE", "1", 1);
        bb_env_invalidate_cache();
        BbGnmDcbReplace::SetReplaceModeForTest(BbGnmDcbReplace::ReplaceMode::FastPm4);
        BbGnmLib::SetMatchedSdkForTest(7u, kSdk350);

        FakeGuestDcb rep_dcb(512);
        Core::FastEntryArgs args_rt{rep_dcb.Ptr(), 0u, reinterpret_cast<u64>(rt0.data()), 0u, 0u, 0u};
        Core::FastEntryArgs args_db{rep_dcb.Ptr(), reinterpret_cast<u64>(db0.data()), 0u, 0u, 0u, 0u};
        Check(BbGnmDcbReplace::ReplaceSetRenderTargetFast(7u, &args_rt).skip_orig == 1u,
              "ReplaceSetRenderTargetFast initial seed succeeded");
        Check(BbGnmDcbReplace::ReplaceSetDepthRenderTargetFast(7u, &args_db).skip_orig == 1u,
              "ReplaceSetDepthRenderTargetFast initial seed succeeded");

        GVK::OpenSyntheticSpanForTest(rep_dcb.CmdPtr());
        u32 rep_dw = 0u;
        Check(BbGnmDcbReplace::ReplaceSetRenderTargetFast(7u, &args_rt).skip_orig == 1u,
              "ReplaceSetRenderTargetFast repeated identical RT");
        Check(GVK::IsThreadSpanOpenForTest(&rep_dw) && rep_dw == 15u,
              "ReplaceSetRenderTargetFast deferred close_dcb_span and kept open span alive");
        Check(BbGnmDcbReplace::ReplaceSetDepthRenderTargetFast(7u, &args_db).skip_orig == 1u,
              "ReplaceSetDepthRenderTargetFast repeated identical DB");
        Check(GVK::IsThreadSpanOpenForTest(&rep_dw) && rep_dw == 39u,
              "ReplaceSetDepthRenderTargetFast deferred close_dcb_span and kept open span alive");

        // Rollback via BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE=0 must call close_dcb_span in replace!
        setenv("BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE", "0", 1);
        bb_env_invalidate_cache();
        GVK::SetSkipNoopRtCloseForTest(0);
        GVK::OpenSyntheticSpanForTest(rep_dcb.CmdPtr());
        Check(BbGnmDcbReplace::ReplaceSetRenderTargetFast(7u, &args_rt).skip_orig == 1u,
              "ReplaceSetRenderTargetFast under SKIP_NOOP_RT_CLOSE=0");
        Check(!GVK::IsThreadSpanOpenForTest(),
              "ReplaceSetRenderTargetFast closes open span when BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE=0");
        unsetenv("BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE");
        bb_env_invalidate_cache();
        BbGnmDcbReplace::ClearReplaceModeOverrideForTest();
        BbGnmHle::SetGnmHleDirectRegsForTest(-1);
    }

    GVK::ClearThreadSpanForTest();
    GVK::SetSkipNoopRtCloseForTest(-1);
    GVK::SetHookDirectModeForTest(-1);
}

void TestHleDirectRecorderEquivalence() {
    constexpr u32 kSdk250 = 0x02500000u;
    auto run_sequence = [&](int hle_mode) {
        BbGnmHle::SetGnmHleDirectRegsForTest(hle_mode);
        BbGnmHle::GnmHleDirectState::ResetAllForTest();
        GVK::SetHookDirectModeForTest(1);
        GVK::SetSkipNoopRtCloseForTest(1);
        BbGnmDcbReplace::SetReplaceModeForTest(BbGnmDcbReplace::ReplaceMode::FastPm4);

        FakeGuestDcb dcb(2048);
        GVK::ObserveDcbRange(dcb.Ptr(), dcb.Begin(), dcb.End(), dcb.CmdPtr());

        auto emit_rt = [&](u32 slot, const u32* rt) {
            const u32 kBytes = (rt == nullptr || rt[0] == 0u) ? 12u : 60u;
            const u64 c = dcb.CmdPtr();
            auto* dst = reinterpret_cast<u32*>(c);
            if (hle_mode) {
                BbGnmHle::GnmHleDirectState::OnSetRenderTarget(dcb.Ptr(), slot, rt, kSdk250, kBytes);
            } else {
                GVK::ObserveHookSetRenderTarget(dcb.Ptr(), slot, rt, kSdk250);
            }
            constexpr u32 kColorBase = 0xA318u;
            constexpr u32 kColorStride = 15u;
            if (kBytes == 12u) {
                dst[0] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
                dst[1] = (kColorBase + slot * kColorStride + 4u) - 0xA000u;
                dst[2] = 0u;
            } else {
                dst[0] = MakeType3Hdr(BbCp::Op::SetContextReg, 12u);
                dst[1] = (kColorBase + slot * kColorStride) - 0xA000u;
                std::memcpy(&dst[2], rt, 11u * sizeof(u32));
                dst[13] = 0xC0001000u;
                dst[14] = rt[6];
            }
            dcb.SetCmdPtr(c + kBytes);
        };

        auto emit_db = [&](const u32* db) {
            const bool present = db != nullptr && (db[3] != 0u || ((db[6] >> 11) & 0x7FFu) != 0u);
            const u32 kBytes = present ? 96u : 24u;
            const u64 c = dcb.CmdPtr();
            auto* dst = reinterpret_cast<u32*>(c);
            if (hle_mode) {
                BbGnmHle::GnmHleDirectState::OnSetDepthRenderTarget(dcb.Ptr(), db, kBytes);
            } else {
                GVK::ObserveHookSetDepthRenderTarget(dcb.Ptr(), db);
            }
            if (!present) {
                dst[0] = MakeType3Hdr(BbCp::Op::SetContextReg, 3u);
                dst[1] = 0x0010u;
                dst[2] = 0u;
                dst[3] = 0u;
                dst[4] = 0xC0001000u;
                dst[5] = 0u;
            } else {
                dst[0] = MakeType3Hdr(BbCp::Op::SetContextReg, 9u);
                dst[1] = 0x0010u;
                std::memcpy(&dst[2], db, 8u * sizeof(u32));
                dst[10] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
                dst[11] = 0x000Fu;
                dst[12] = db[11];
                dst[13] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
                dst[14] = 0x0002u;
                dst[15] = db[8];
                dst[16] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
                dst[17] = 0x0005u;
                dst[18] = db[9];
                dst[19] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
                dst[20] = 0x02AFu;
                dst[21] = db[10];
                dst[22] = 0xC0001000u;
                dst[23] = BbGnmHle::ExtractDepthRenderTargetExtent(db);
            }
            dcb.SetCmdPtr(c + kBytes);
        };

        auto emit_ctx_reg = [&](u32 reg_word, u32 val, u32 hook_id) {
            const u64 c = dcb.CmdPtr();
            auto* dst = reinterpret_cast<u32*>(c);
            if (hle_mode) {
                BbGnmHle::GnmHleDirectState::OnSetContextReg(dcb.Ptr(), reg_word, val, 12u);
            } else {
                GVK::ObserveHookSetReg(dcb.Ptr(), 12u, reg_word, val, hook_id);
            }
            dst[0] = MakeType3Hdr(BbCp::Op::SetContextReg, 2u);
            dst[1] = reg_word - 0xA000u;
            dst[2] = val;
            dcb.SetCmdPtr(c + 12u);
        };

        auto emit_draw_auto = [&](u32 count) {
            const u64 c = dcb.CmdPtr();
            auto* dst = reinterpret_cast<u32*>(c);
            GVK::ObserveDcbDraw(dcb.Ptr(), 1u, dcb.Begin(), dcb.End(), c, 0u, count, 0u);
            dst[0] = MakeType3Hdr(BbCp::Op::DrawIndexAuto, 2u);
            dst[1] = count;
            dst[2] = 2u;
            dcb.SetCmdPtr(c + 12u);
        };

        std::array<u32, 11> rt_base{};
        rt_base[1] = 0xFFu;
        rt_base[2] = 0x1FFFu;
        rt_base[4] = 0x28u;
        rt_base[6] = (1080u << 16) | 1920u;

        std::array<u32, 14> db0{};
        db0[0] = 3u;
        db0[1] = 1u;
        db0[2] = 0x200000u;
        db0[3] = 0x210000u;
        db0[6] = (135u << 11) | 239u; // macro-tile height 136 * 8 = 1088
        db0[7] = 0x1FFFFu;
        db0[9] = 0x220000u;
        db0[11] = 1u;
        db0[12] = (1080u << 16) | 1920u; // unpadded m_size = 1920x1080

        // Pass 1: 5-MRT G-buffer + DB
        for (u32 slot = 0; slot < 5u; ++slot) {
            rt_base[0] = 0x100000u + slot * 0x10000u;
            emit_rt(slot, rt_base.data());
        }
        emit_db(db0.data());
        emit_ctx_reg(0xA08Eu, 0xFFFFFu, 0x1072FD0u);
        emit_ctx_reg(0xA200u, 0x7u, 0x10734C0u);
        emit_draw_auto(3u);

        // Open a synthetic span to verify span-break & no-op RT/DB behavior under open span.
        GVK::OpenSyntheticSpanForTest(dcb.CmdPtr());
        // No-op RT0 and DB must keep open span alive.
        rt_base[0] = 0x100000u;
        emit_rt(0u, rt_base.data());
        emit_db(db0.data());
        // Draw at current cmdptr so ConsumeAndWalkStream processes the buffered HLE ops!
        emit_draw_auto(3u);
        const bool open_after_noop = GVK::IsThreadSpanOpenForTest();

        // Changing DB[11] (0xA00F) or DB[10] (0xA2AF) while DB[0..9] are identical:
        if (!GVK::IsThreadSpanOpenForTest()) {
            GVK::OpenSyntheticSpanForTest(dcb.CmdPtr());
        }
        auto db1 = db0;
        db1[11] = 2u;
        emit_db(db1.data());
        emit_draw_auto(3u);
        const bool open_after_db11_change = GVK::IsThreadSpanOpenForTest();

        // Wave 7A check 1: waitForGraphicsWrites (IT_ACQUIRE_MEM, 28B) keeps open span alive
        // identically in both HLE=0 and HLE=1.
        if (!GVK::IsThreadSpanOpenForTest()) {
            GVK::OpenSyntheticSpanForTest(dcb.CmdPtr());
        }
        {
            const u64 c_acq = dcb.CmdPtr();
            auto* dst_acq = reinterpret_cast<u32*>(c_acq);
            if (hle_mode) {
                BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(dcb.Ptr(), 28u);
            } else {
                GVK::ObserveHookAdvanceRaw(dcb.Ptr(), 28u, 0x1077F40u);
            }
            dst_acq[0] = MakeType3Hdr(BbCp::Op::AcquireMem, 6u);
            for (u32 k = 1u; k < 7u; ++k) {
                dst_acq[k] = 0u;
            }
            dcb.SetCmdPtr(c_acq + 28u);
        }
        emit_draw_auto(3u);
        const bool open_after_acquire_mem = GVK::IsThreadSpanOpenForTest();

        // Wave 7A check 2: changing DB[12] unpadded m_size (1080 -> 1088) while DB[0..11] stay
        // bit-identical MUST NOT be misclassified as a no-op DB bind under an open span!
        if (!GVK::IsThreadSpanOpenForTest()) {
            GVK::OpenSyntheticSpanForTest(dcb.CmdPtr());
        }
        auto db_padded_ext = db1;
        db_padded_ext[12] = (1088u << 16) | 1920u;
        emit_db(db_padded_ext.data());
        emit_draw_auto(3u);
        const bool open_after_db12_change = GVK::IsThreadSpanOpenForTest();

        // Pass 2: Fog / post pass (1 MRT, no DB) while a span is open
        if (!GVK::IsThreadSpanOpenForTest()) {
            GVK::OpenSyntheticSpanForTest(dcb.CmdPtr());
        }
        rt_base[0] = 0x300000u;
        emit_rt(0u, rt_base.data());
        for (u32 slot = 1u; slot < 5u; ++slot) {
            emit_rt(slot, nullptr);
        }
        emit_db(nullptr);
        emit_ctx_reg(0xA08Eu, 0xFu, 0x1072FD0u);
        emit_ctx_reg(0xA200u, 0u, 0x10734C0u);
        emit_draw_auto(3u);

        GVK::DcbStream* st = GVK::FindThreadDcbStreamForTest(dcb.Ptr());
        Check(st != nullptr, "stream exists after HLE/HookDirect sequence");
        struct Result {
            u64 walk_cursor;
            bool predicated;
            bool open_after_noop;
            bool open_after_db11_change;
            bool open_after_acquire_mem;
            bool open_after_db12_change;
            std::array<u32, 8> cb_bases;
            u32 db_z_info;
            u32 tmask;
            u32 depth_ctl;
        } res{};
        res.walk_cursor = st->walk_cursor - dcb.Begin();
        res.predicated = st->predicated;
        res.open_after_noop = open_after_noop;
        res.open_after_db11_change = open_after_db11_change;
        res.open_after_acquire_mem = open_after_acquire_mem;
        res.open_after_db12_change = open_after_db12_change;
        for (u32 i = 0; i < 8u; ++i) {
            res.cb_bases[i] = st->shadow.reg_array[0xA318u + i * 15u];
        }
        res.db_z_info = st->shadow.reg_array[0xA010u];
        res.tmask = st->shadow.reg_array[0xA08Eu];
        res.depth_ctl = st->shadow.reg_array[0xA200u];

        GVK::CloseDcbSpan(dcb.Ptr());
        GVK::ClearThreadSpanForTest();
        BbGnmDcbReplace::ClearReplaceModeOverrideForTest();
        GVK::SetSkipNoopRtCloseForTest(-1);
        GVK::SetHookDirectModeForTest(-1);
        BbGnmHle::SetGnmHleDirectRegsForTest(-1);
        return res;
    };

    const auto r0 = run_sequence(0);
    const auto r1 = run_sequence(1);
    Check(r0.walk_cursor == r1.walk_cursor, "walk_cursor matches between HLE=0 and HLE=1");
    Check(r0.predicated == r1.predicated, "predicated matches between HLE=0 and HLE=1");
    Check(r0.open_after_noop == r1.open_after_noop,
          "open_after_noop matches between HLE=0 and HLE=1");
    Check(r0.open_after_db11_change == r1.open_after_db11_change,
          "open_after_db11_change matches between HLE=0 and HLE=1");
    Check(r0.open_after_acquire_mem == r1.open_after_acquire_mem,
          "IT_ACQUIRE_MEM open-span state matches between HLE=0 and HLE=1");
    Check(!r0.open_after_db12_change && !r1.open_after_db12_change,
          "changing DB[12] unpadded extent breaks open span in both HLE=0 and HLE=1");
    Check(r0.cb_bases == r1.cb_bases, "CB bases match between HLE=0 and HLE=1");
    Check(r0.db_z_info == r1.db_z_info, "DB_Z_INFO matches between HLE=0 and HLE=1");
    Check(r0.tmask == r1.tmask, "CB_TARGET_MASK matches between HLE=0 and HLE=1");
    Check(r0.depth_ctl == r1.depth_ctl, "DB_DEPTH_CONTROL matches between HLE=0 and HLE=1");
}

} // namespace

int main() {
    // Enable BB_GAME_VK_DIRECT for recorder hook entry points in this standalone test process.
    setenv("BB_GAME_VK_DIRECT", "1", 1);
    bb_env_invalidate_cache();

    TestCompactRegsFootprint();
    TestBijectionAndHoleIsolation();
    TestCrossSubpageWriteDirtyDeltaAndSpanTracker();
    GVK::InitHeadlessRecorderForTest();
    TestBug1NoDeadHookDirectStreamAllocation();
    TestBug2DrawDedupAndBug3NoopRtClose();
    TestHleDirectRecorderEquivalence();
    GVK::ShutdownHeadlessRecorderForTest();

    std::printf("task2-compact-regs-hook-direct-test: ALL %d checks PASSED "
                "(sizeof(Gcn::Regs) = %zu bytes)\n",
                g_checks, sizeof(Gcn::Regs));
    return 0;
}

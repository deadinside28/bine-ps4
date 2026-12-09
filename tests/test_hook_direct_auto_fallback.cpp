// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
// Unit test for BB_HOOK_DIRECT_AUTO_FALLBACK=1 (and =0 rollback).

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "render/game_vk_hook_direct.h"
#include "render/game_vk_recorder.h"
#include "shim/bb_env.h"

namespace {

namespace GVK = Vulkan::GameVkDirect;

int g_checks = 0;

void Check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [check #%d]: %s\n", g_checks, msg);
        std::abort();
    }
}

struct FakeGuestDcb {
    std::vector<u32> words;
    std::array<u64, 4> hdr{};

    explicit FakeGuestDcb(size_t dwords) : words(dwords, 0xC0001000u) {
        const u64 begin = reinterpret_cast<u64>(words.data());
        const u64 end = begin + words.size() * sizeof(u32);
        hdr[0] = begin;
        hdr[1] = end;
        hdr[2] = begin;
    }

    u64 Ptr() const noexcept { return reinterpret_cast<u64>(hdr.data()); }
    u64 Begin() const noexcept { return hdr[0]; }
    u64 End() const noexcept { return hdr[1]; }
    u64 CmdPtr() const noexcept { return hdr[2]; }
    void SetCmdPtr(u64 p) noexcept { hdr[2] = p; }
};

void TestInvalidPacketWordFallback() {
    int32_t gvd_flag = 1;
    GVK::RegisterHookDirectEnabledFlagPtr(&gvd_flag);
    GVK::SetHookDirectModeForTest(1); // HookDirectMode::On

    // 1. Rollback (=0): invalid packet word sets walk_lost=true and keeps HookDirectOn() active.
    {
        GVK::ResetHookDirectAutoFallbackForTest();
        GVK::SetHookDirectAutoFallbackForTest(0);
        gvd_flag = 1;

        FakeGuestDcb dcb(2048);
        GVK::ObserveDcbRange(dcb.Ptr(), dcb.Begin(), dcb.End(), dcb.CmdPtr());
        GVK::ObserveHookSetReg(dcb.Ptr(), 12u, 0xA08Eu, 0xFu, 0x1072FD0u);
        dcb.SetCmdPtr(dcb.CmdPtr() + 12u);

        // Simulate uncovered direct PM4 write containing an invalid packet word.
        *reinterpret_cast<u32*>(dcb.CmdPtr()) = 0x00200020u;
        dcb.SetCmdPtr(dcb.CmdPtr() + 16u);

        GVK::ObserveHookSetReg(dcb.Ptr(), 12u, 0xA08Eu, 0xFu, 0x1072FD0u);
        const GVK::DcbStream* st = GVK::FindThreadDcbStreamForTest(dcb.Ptr());
        Check(st != nullptr, "auto-fallback=0 stream exists");
        Check(GVK::HookDirectOn(), "auto-fallback=0 keeps HookDirectOn() active");
        Check(!GVK::HookDirectAutoDisabled(), "auto-fallback=0 does not set auto-disabled");
        Check(st->walk_lost, "auto-fallback=0 marks walk_lost on invalid packet word");
        Check(gvd_flag == 1, "auto-fallback=0 keeps hook_direct_enabled_ptr == 1");

        GVK::CloseDcbSpan(dcb.Ptr());
        GVK::ClearThreadSpanForTest();
    }

    // 2. Default (=1): invalid packet word disables HookDirect, clears walk_lost, and syncs cursor.
    {
        GVK::ResetHookDirectAutoFallbackForTest();
        GVK::SetHookDirectAutoFallbackForTest(1);
        gvd_flag = 1;

        FakeGuestDcb dcb(2048);
        GVK::ObserveDcbRange(dcb.Ptr(), dcb.Begin(), dcb.End(), dcb.CmdPtr());
        GVK::ObserveHookSetReg(dcb.Ptr(), 12u, 0xA08Eu, 0xFu, 0x1072FD0u);
        dcb.SetCmdPtr(dcb.CmdPtr() + 12u);

        *reinterpret_cast<u32*>(dcb.CmdPtr()) = 0x00200020u;
        dcb.SetCmdPtr(dcb.CmdPtr() + 16u);

        GVK::ObserveHookSetReg(dcb.Ptr(), 12u, 0xA08Eu, 0xFu, 0x1072FD0u);
        const GVK::DcbStream* st = GVK::FindThreadDcbStreamForTest(dcb.Ptr());
        Check(st != nullptr, "auto-fallback=1 stream exists");
        Check(!GVK::HookDirectOn(), "auto-fallback=1 disables HookDirectOn() on invalid word");
        Check(!GVK::HookDirectEnabled(),
              "auto-fallback=1 disables HookDirectEnabled() on invalid word");
        Check(GVK::HookDirectAutoDisabled(), "auto-fallback=1 sets HookDirectAutoDisabled()");
        Check(!st->walk_lost, "auto-fallback=1 clears walk_lost for clean PM4 WalkTo");
        Check(st->walk_cursor == dcb.CmdPtr(),
              "auto-fallback=1 aligns walk_cursor to current cmdptr");
        Check(gvd_flag == 0, "auto-fallback=1 clears hook_direct_enabled_ptr to 0");

        GVK::CloseDcbSpan(dcb.Ptr());
        GVK::ClearThreadSpanForTest();
    }

    // 3. Default (=1): >50% PM4-gap draws after warmup (>=256 draws) triggers auto-fallback.
    {
        GVK::ResetHookDirectAutoFallbackForTest();
        GVK::ResetHookDirectCountersForTest();
        GVK::SetHookDirectAutoFallbackForTest(1);
        gvd_flag = 1;

        GVK::AddHookDirectBatchStats(4096u, 0u, 0u, 100u, 10u);
        Check(GVK::HookDirectOn(), "warmup (<256 draws) keeps HookDirectOn() active");

        GVK::AddHookDirectBatchStats(0u, 16384u, 8u, 0u, 200u);
        Check(!GVK::HookDirectOn(),
              "auto-fallback=1 disables HookDirectOn() when PM4-gap draws > 50%");
        Check(GVK::HookDirectAutoDisabled(),
              "auto-fallback=1 sets HookDirectAutoDisabled() on >50% PM4-gap draws");
        Check(gvd_flag == 0, "auto-fallback=1 clears hook_direct_enabled_ptr on gap ratio");
    }

    GVK::ResetHookDirectAutoFallbackForTest();
    GVK::ResetHookDirectCountersForTest();
    GVK::RegisterHookDirectEnabledFlagPtr(nullptr);
    GVK::SetHookDirectAutoFallbackForTest(-1);
    GVK::SetHookDirectModeForTest(-1);
}

} // namespace

int main() {
    setenv("BB_GAME_VK_DIRECT", "1", 1);
    bb_env_invalidate_cache();

    GVK::InitHeadlessRecorderForTest();
    TestInvalidPacketWordFallback();
    GVK::ShutdownHeadlessRecorderForTest();

    std::printf("hook-direct-auto-fallback-test: ALL %d checks PASSED\n", g_checks);
    return 0;
}

// SPDX-License-Identifier: MPL-2.0
// Autonomous unit tests for fast Xbyak replace trampolines (Core::InstallFastGuestReplaceHook),
// Gnm::CommandBuffer binary contracts (BbGnmDcbReplace), Zero-CP / HookDirect compatibility,
// and UnmetWaitLabel deferral (BB_ZERO_CP_ALLOW_UNMET_WAIT).
#include "cp/cp_pm4.h"
#include "cp/zero_cp_assembler.h"
#include "gnm_lib/bbport_gnm_dcb_replace.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "render/game_vk_hook_direct.h"
#include "shim/bbport_guest_code_hooks.h"
#include "shim/bine_host_bridge.h"
#include "shim/fast_entry_hook.h"

#include <sys/mman.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <xbyak/xbyak.h>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using namespace Xbyak::util;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

void* NullLowMap(std::size_t, int) { return nullptr; }

const bool g_register_test_low_map = [] {
    static BineRuntimeServices svc{};
    bine_runtime_services_init(&svc);
    svc.low_map = NullLowMap;
    BineHost::RegisterRuntimeServices(&svc);
    return true;
}();

// Helper matching the exact stack layout of InstallFastGuestReplaceHook so unit tests can invoke
// FastEntryReplacer functions directly with xmm0..xmm7 populated below FastEntryArgs.
struct alignas(16) StackedFastCallArgs {
    alignas(16) std::array<std::array<u8, 16>, 8> xmm{};
    Core::FastEntryArgs args{};
    u64 rax = 0;

    void SetFloat(u32 idx, float v) noexcept {
        std::memset(xmm[idx].data(), 0, 16);
        std::memcpy(xmm[idx].data(), &v, sizeof(float));
    }

    [[nodiscard]] u32 ReadXmmU32(u32 idx) const noexcept {
        u32 v = 0;
        std::memcpy(&v, xmm[idx].data(), sizeof(v));
        return v;
    }
};
static_assert(offsetof(StackedFastCallArgs, args) == 8 * 16,
              "StackedFastCallArgs must place xmm0..xmm7 directly below FastEntryArgs");

struct FakeCommandBuffer {
    u64 beginptr = 0; // +0x00
    u64 endptr = 0;   // +0x08
    u64 cmdptr = 0;   // +0x10
    u64 cb_func = 0;  // +0x18
    u64 cb_udata = 0; // +0x20
};

struct Code : Xbyak::CodeGenerator {
    explicit Code(void* where) : Xbyak::CodeGenerator(4096, where) {}
};

void* MapExecPage() {
    void* p = mmap(nullptr, 1u << 16, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    return p;
}

// ---- Test 1: Live Xbyak trampoline InstallFastGuestReplaceHook --------------------------------

struct TrampolineCallState {
    u64 gpr[6]{};
    float flt[4]{};
    u64 callee_saved_before[6]{};
    u64 callee_saved_after[6]{};
};

u64 g_orig_called = 0;
u64 g_orig_gpr[6]{};
u32 g_orig_flt_bits[4]{};

bool g_replacer_should_skip = true;
u64 g_replacer_ret_value = 0xCAFEBABE12340000ull;
u64 g_replacer_seen_tag = 0;
Core::FastEntryArgs g_replacer_seen_args{};
u32 g_replacer_seen_flt_bits[4]{};
bool g_replacer_stack_aligned = false;

__attribute__((noinline, sysv_abi)) Core::FastReplaceOutcome
TestReplacer(u64 tag, const Core::FastEntryArgs* args) {
    g_replacer_stack_aligned =
        (reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)) & 15u) == 0u;
    g_replacer_seen_tag = tag;
    g_replacer_seen_args = *args;
    const auto* xmm_base = reinterpret_cast<const u8*>(args) - 8 * 16;
    for (int i = 0; i < 4; ++i) {
        std::memcpy(&g_replacer_seen_flt_bits[i], xmm_base + i * 16, sizeof(u32));
    }
    // Clobber every volatile register permitted by System V ABI to verify trampoline restoration.
    asm volatile("xorps %%xmm0, %%xmm0\n xorps %%xmm1, %%xmm1\n xorps %%xmm2, %%xmm2\n"
                 "xorps %%xmm3, %%xmm3\n xorps %%xmm4, %%xmm4\n xorps %%xmm5, %%xmm5\n"
                 "xorps %%xmm6, %%xmm6\n xorps %%xmm7, %%xmm7\n"
                 "xor %%ecx, %%ecx\n xor %%r8d, %%r8d\n xor %%r9d, %%r9d\n"
                 "xor %%r10d, %%r10d\n xor %%r11d, %%r11d\n"
                 :
                 :
                 : "rcx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
                   "xmm6", "xmm7", "cc", "memory");
    if (g_replacer_should_skip) {
        return Core::FastReplaceOutcome{g_replacer_ret_value, 1u};
    }
    return Core::FastReplaceOutcome{0u, 0u};
}

struct GeneratedTarget {
    u8* start = nullptr;
    std::size_t prologue_len = 0;
    std::vector<u8> prologue_bytes{};
};

GeneratedTarget EmitTestGuestFunction(u8* where) {
    Code c(where);
    c.push(rbp);
    c.mov(rbp, rsp);
    c.mov(r11, reinterpret_cast<u64>(&g_orig_called));
    const std::size_t prologue_len = c.getSize();
    c.inc(qword[r11]);
    c.mov(r10, reinterpret_cast<u64>(g_orig_gpr));
    c.mov(qword[r10 + 0], rdi);
    c.mov(qword[r10 + 8], rsi);
    c.mov(qword[r10 + 16], rdx);
    c.mov(qword[r10 + 24], rcx);
    c.mov(qword[r10 + 32], r8);
    c.mov(qword[r10 + 40], r9);
    c.mov(r10, reinterpret_cast<u64>(g_orig_flt_bits));
    for (int i = 0; i < 4; ++i) {
        c.movd(dword[r10 + i * 4], Xbyak::Xmm(i));
    }
    c.mov(eax, 0x11223344u);
    c.pop(rbp);
    c.ret();
    return GeneratedTarget{where, prologue_len,
                           std::vector<u8>(where, where + prologue_len)};
}

// Caller that seeds callee-saved registers with known sentinels, invokes target, and verifies
// all callee-saved registers survive untouched.
void* EmitCheckedCaller(u8* where, const void* target) {
    Code c(where);
    c.push(rbp);
    c.push(rbx);
    c.push(r12);
    c.push(r13);
    c.push(r14);
    c.push(r15);
    c.sub(rsp, 8); // 6 pushes (48B) + ret (8B) + 8B = 64B -> 16-byte aligned before call

    c.mov(rbx, rdi); // TrampolineCallState*
    c.mov(r12, 0x1212121212121212ull);
    c.mov(r13, 0x1313131313131313ull);
    c.mov(r14, 0x1414141414141414ull);
    c.mov(r15, 0x1515151515151515ull);
    c.mov(rbp, 0x5555555555555555ull);

    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_before) + 0], rbx);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_before) + 8], rbp);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_before) + 16], r12);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_before) + 24], r13);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_before) + 32], r14);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_before) + 40], r15);

    for (int i = 0; i < 4; ++i) {
        c.movss(Xbyak::Xmm(i), dword[rbx + offsetof(TrampolineCallState, flt) + i * 4]);
    }
    c.mov(rdi, qword[rbx + offsetof(TrampolineCallState, gpr) + 0]);
    c.mov(rsi, qword[rbx + offsetof(TrampolineCallState, gpr) + 8]);
    c.mov(rdx, qword[rbx + offsetof(TrampolineCallState, gpr) + 16]);
    c.mov(rcx, qword[rbx + offsetof(TrampolineCallState, gpr) + 24]);
    c.mov(r8, qword[rbx + offsetof(TrampolineCallState, gpr) + 32]);
    c.mov(r9, qword[rbx + offsetof(TrampolineCallState, gpr) + 40]);

    c.call(target);

    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_after) + 0], rbx);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_after) + 8], rbp);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_after) + 16], r12);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_after) + 24], r13);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_after) + 32], r14);
    c.mov(qword[rbx + offsetof(TrampolineCallState, callee_saved_after) + 40], r15);

    c.add(rsp, 8);
    c.pop(r15);
    c.pop(r14);
    c.pop(r13);
    c.pop(r12);
    c.pop(rbx);
    c.pop(rbp);
    c.ret();
    return where;
}

void TestFastReplaceTrampoline() {
    auto* page = static_cast<u8*>(MapExecPage());
    const GeneratedTarget target = EmitTestGuestFunction(page);
    auto caller = reinterpret_cast<u64 (*)(TrampolineCallState*)>(
        EmitCheckedCaller(page + 1024, target.start));

    TrampolineCallState st{};
    st.gpr[0] = 0x1001ull;
    st.gpr[1] = 0x2002ull;
    st.gpr[2] = 0x3003ull;
    st.gpr[3] = 0x4004ull;
    st.gpr[4] = 0x5005ull;
    st.gpr[5] = 0x6006ull;
    st.flt[0] = 1.25f;
    st.flt[1] = -2.5f;
    st.flt[2] = 3.75f;
    st.flt[3] = 42.0f;

    u32 expected_flt_bits[4]{};
    std::memcpy(expected_flt_bits, st.flt, sizeof(expected_flt_bits));

    CHECK(Core::InstallFastGuestReplaceHook(target.start, target.prologue_bytes, 99u,
                                            &TestReplacer));

    // Case A: skip_orig = 1 -> replacer runs, returns ret_rax, original function is NOT called.
    g_orig_called = 0;
    std::memset(g_orig_gpr, 0, sizeof(g_orig_gpr));
    std::memset(g_orig_flt_bits, 0, sizeof(g_orig_flt_bits));
    g_replacer_should_skip = true;
    g_replacer_ret_value = 0xCAFEBABE12340000ull;

    const u64 r_skip = caller(&st);
    CHECK(r_skip == g_replacer_ret_value);
    CHECK(g_orig_called == 0u);
    CHECK(g_replacer_stack_aligned);
    CHECK(g_replacer_seen_tag == 99u);
    CHECK(g_replacer_seen_args.rdi == st.gpr[0] && g_replacer_seen_args.rsi == st.gpr[1] &&
          g_replacer_seen_args.rdx == st.gpr[2] && g_replacer_seen_args.rcx == st.gpr[3] &&
          g_replacer_seen_args.r8 == st.gpr[4] && g_replacer_seen_args.r9 == st.gpr[5]);
    CHECK(std::memcmp(g_replacer_seen_flt_bits, expected_flt_bits, sizeof(expected_flt_bits)) == 0);
    CHECK(std::memcmp(st.callee_saved_before, st.callee_saved_after,
                      sizeof(st.callee_saved_before)) == 0);

    // Case B: skip_orig = 0 (RunOriginal) -> restores rdi..r9 & xmm0..xmm3 and executes original.
    g_orig_called = 0;
    g_replacer_should_skip = false;
    const u64 r_orig = caller(&st);
    CHECK(r_orig == 0x11223344ull);
    CHECK(g_orig_called == 1u);
    CHECK(std::memcmp(g_orig_gpr, st.gpr, sizeof(st.gpr)) == 0);
    CHECK(std::memcmp(g_orig_flt_bits, expected_flt_bits, sizeof(expected_flt_bits)) == 0);
    CHECK(std::memcmp(st.callee_saved_before, st.callee_saved_after,
                      sizeof(st.callee_saved_before)) == 0);

    munmap(page, 1u << 16);
    std::puts("[PASS] TestFastReplaceTrampoline");
}

// ---- Test 2: Exact Gnm::CommandBuffer binary contracts & overflow delegation ------------------

void TestCommandBufferContracts() {
    BbGnmDcbReplace::SetReplaceModeForTest(BbGnmDcbReplace::ReplaceMode::FastPm4);
    BbGnmDcbReplace::SetNopGuardForTest(true);
    BbGnmDcbReplace::ResetStatsForTest();
    BbGnmLib::SetMatchedSdkForTest(7u, 0x03508001u);

    alignas(64) std::array<u32, 4096> mem{};
    FakeCommandBuffer cb{};
    cb.beginptr = reinterpret_cast<u64>(mem.data());
    cb.endptr = reinterpret_cast<u64>(mem.data() + mem.size());
    cb.cmdptr = cb.beginptr;
    const u64 cb_va = reinterpret_cast<u64>(&cb);

    auto expect_delta = [&](u32 expected_bytes, Core::FastReplaceOutcome out, u64 before) {
        CHECK(out.skip_orig == 1u);
        CHECK(cb.cmdptr == before + expected_bytes);
    };

    // setVsShader (+116B)
    u32 vs_regs[7] = {0x123400u, 0u, 0x00100020u, 0x00000004u, 0x11u, 0x22u, 0x33u};
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, reinterpret_cast<u64>(vs_regs), 0u, 0u, 0u, 0u};
        const u64 before = cb.cmdptr;
        expect_delta(116u, BbGnmDcbReplace::ReplaceSetVsShaderFast(7u, &call.args), before);
    }

    // setPsShader350 (+160B)
    u32 ps_regs[12] = {0x567800u, 0u, 0x11u, 0x22u, 0x33u, 0x44u,
                       0x55u, 0x66u, 0x77u, 0x88u, 0x99u, 0xFu};
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, reinterpret_cast<u64>(ps_regs), 0u, 0u, 0u, 0u};
        const u64 before = cb.cmdptr;
        expect_delta(160u, BbGnmDcbReplace::ReplaceSetPsShader350Fast(7u, &call.args), before);
    }

    // setVsharp (+32B), setTsharp (+48B), setSsharp (+32B), setPointer (+16B), setUserData (+12B)
    u32 sharp8[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, 1u /*Ps*/, 0u, reinterpret_cast<u64>(sharp8), 0u, 0u};
        u64 before = cb.cmdptr;
        expect_delta(32u, BbGnmDcbReplace::ReplaceSetVsharpFast(7u, &call.args), before);
        before = cb.cmdptr;
        expect_delta(48u, BbGnmDcbReplace::ReplaceSetTsharpFast(7u, &call.args), before);
        before = cb.cmdptr;
        expect_delta(32u, BbGnmDcbReplace::ReplaceSetSsharpFast(7u, &call.args), before);
        call.args = {cb_va, 2u /*Vs*/, 4u, 0x0000000123456780ull, 0u, 0u};
        before = cb.cmdptr;
        expect_delta(16u, BbGnmDcbReplace::ReplaceSetPointerFast(7u, &call.args), before);
        call.args = {cb_va, 2u /*Vs*/, 0u, 0xDEADBEEFu, 0u, 0u};
        before = cb.cmdptr;
        expect_delta(12u, BbGnmDcbReplace::ReplaceSetUserDataFast(7u, &call.args), before);
    }

    // setUserDataRegion (+(4+N)*4 B)
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, 1u /*Ps*/, 2u, reinterpret_cast<u64>(sharp8), 5u, 0u};
        const u64 before = cb.cmdptr;
        expect_delta((4u + 5u) * 4u, BbGnmDcbReplace::ReplaceSetUserDataRegionFast(7u, &call.args),
                     before);
    }

    // setRenderTarget (+60B non-null, +12B null) + CbDbExtent NOP hint
    u32 rt_regs[11] = {0x4000u, 0x10u, 0x20u, 0x30u, 0x40u, 0x50u,
                       0x01000100u, 0u, 0u, 0u, 0u};
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, 0u, reinterpret_cast<u64>(rt_regs), 0u, 0u, 0u};
        u64 before = cb.cmdptr;
        expect_delta(60u, BbGnmDcbReplace::ReplaceSetRenderTargetFast(7u, &call.args), before);
        const auto* rt_pkt = reinterpret_cast<const u32*>(before);
        CHECK(rt_pkt[13] == 0xC0001000u);
        CHECK(rt_pkt[14] == 0x01000100u);
        call.args = {cb_va, 0u, 0u, 0u, 0u, 0u};
        before = cb.cmdptr;
        expect_delta(12u, BbGnmDcbReplace::ReplaceSetRenderTargetFast(7u, &call.args), before);
    }

    // setDepthRenderTarget (+96B present, +24B null) + CbDbExtent NOP hint from DB_DEPTH_SIZE
    u32 db_regs[12] = {0x1u, 0x2u, 0x3u, 0x5000u /*z_read_base*/, 0x5u, 0x6u,
                       (99u << 11) | 159u /*1280x800 in 8x8 tiles*/, 0x8u, 0x9u, 0xAu, 0xBu, 0xCu};
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, reinterpret_cast<u64>(db_regs), 0u, 0u, 0u, 0u};
        u64 before = cb.cmdptr;
        expect_delta(96u, BbGnmDcbReplace::ReplaceSetDepthRenderTargetFast(7u, &call.args), before);
        const auto* db_pkt = reinterpret_cast<const u32*>(before);
        CHECK(db_pkt[22] == 0xC0001000u);
        CHECK(db_pkt[23] == ((800u << 16) | 1280u));
        call.args = {cb_va, 0u, 0u, 0u, 0u, 0u};
        before = cb.cmdptr;
        expect_delta(24u, BbGnmDcbReplace::ReplaceSetDepthRenderTargetFast(7u, &call.args), before);
    }

    // Single (+12B) and pair (+16B) reg setters + setViewport (+48B) + setBlendColor (+24B)
    {
        StackedFastCallArgs call{};
        call.args = {cb_va, 0xFu, 0u, 0u, 0u, 0u};
        u64 before = cb.cmdptr;
        expect_delta(12u, BbGnmDcbReplace::ReplaceSetRenderTargetMaskFast(7u, &call.args), before);
        call.args = {cb_va, 0u, 0u, 1920u, 1080u, 0u};
        before = cb.cmdptr;
        expect_delta(16u, BbGnmDcbReplace::ReplaceSetScreenScissorFast(7u, &call.args), before);
        call.SetFloat(0, 0.25f);
        call.SetFloat(1, 0.5f);
        call.SetFloat(2, 0.75f);
        call.SetFloat(3, 1.0f);
        call.args = {cb_va, 0u, 0u, 0u, 0u, 0u};
        before = cb.cmdptr;
        expect_delta(24u, BbGnmDcbReplace::ReplaceSetBlendColorFast(7u, &call.args), before);

        u32 vp_scale[3] = {0x3F800000u, 0x3F800000u, 0x3F800000u};
        u32 vp_off[3] = {0u, 0u, 0u};
        call.SetFloat(0, 0.0f);
        call.SetFloat(1, 1.0f);
        call.args = {cb_va, 0u, reinterpret_cast<u64>(vp_scale), reinterpret_cast<u64>(vp_off),
                     0u, 0u};
        before = cb.cmdptr;
        expect_delta(48u, BbGnmDcbReplace::ReplaceSetViewportFast(7u, &call.args), before);
    }

    // allocateFromCommandBuffer with varying alignments (align_pow2 = 2, 4, 6, 8)
    for (u32 align_pow2 : {2u, 4u, 6u, 8u}) {
        StackedFastCallArgs call{};
        call.args = {cb_va, 28u, align_pow2, 0u, 0u, 0u};
        const u64 before = cb.cmdptr;
        const u64 align = u64(1) << align_pow2;
        const u64 expected_slice = (before + 8ull + align - 1ull) & ~(align - 1ull);
        const u64 expected_end = (expected_slice + 28ull + 3ull) & ~3ull;
        const auto out = BbGnmDcbReplace::ReplaceAllocateFast(7u, &call.args);
        CHECK(out.skip_orig == 1u);
        CHECK(out.ret_rax == expected_slice);
        CHECK((out.ret_rax & (align - 1ull)) == 0u);
        CHECK(cb.cmdptr == expected_end);
        // Verify valid PM4 IT_NOP header wraps the entire allocated block.
        const auto* pkt = reinterpret_cast<const u32*>(before);
        const u32 total_dwords = static_cast<u32>((expected_end - before) >> 2);
        CHECK(pkt[0] == (0xC0001000u | ((total_dwords - 2u) << 16)));
        CHECK(pkt[1] == 0x68750000u);
    }

    // CCB methods: writeToCpRam, cpRamDump, incrementCeCounter, waitOnDeCounterDiff, allocateCpRamWrite
    {
        alignas(64) std::array<u32, 512> ccb_mem{};
        FakeCommandBuffer ccb{};
        ccb.beginptr = reinterpret_cast<u64>(ccb_mem.data());
        ccb.endptr = reinterpret_cast<u64>(ccb_mem.data() + ccb_mem.size());
        ccb.cmdptr = ccb.beginptr;
        const u64 ccb_va = reinterpret_cast<u64>(&ccb);
        u32 payload[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};

        StackedFastCallArgs call{};
        call.args = {ccb_va, 0x40u, reinterpret_cast<u64>(payload), 4u, 0u, 0u};
        u64 before = ccb.cmdptr;
        CHECK(BbGnmDcbReplace::ReplaceCcbWriteConstRamFast(7u, &call.args).skip_orig == 1u);
        CHECK(ccb.cmdptr == before + (2u + 4u) * 4u);

        call.args = {ccb_va, 0x0000000100002000ull, 0x40u, 4u, 0u, 0u};
        before = ccb.cmdptr;
        CHECK(BbGnmDcbReplace::ReplaceCcbDumpConstRamFast(7u, &call.args).skip_orig == 1u);
        CHECK(ccb.cmdptr == before + 20u);

        call.args = {ccb_va, 0u, 0u, 0u, 0u, 0u};
        before = ccb.cmdptr;
        CHECK(BbGnmDcbReplace::ReplaceCcbIncrementCeFast(7u, &call.args).skip_orig == 1u);
        CHECK(ccb.cmdptr == before + 8u);

        call.args = {ccb_va, 1u, 0u, 0u, 0u, 0u};
        before = ccb.cmdptr;
        CHECK(BbGnmDcbReplace::ReplaceCcbWaitOnDeCounterDiffFast(7u, &call.args).skip_orig == 1u);
        CHECK(ccb.cmdptr == before + 8u);

        call.args = {ccb_va, 0x80u, 6u, 0u, 0u, 0u};
        before = ccb.cmdptr;
        const auto alloc_out = BbGnmDcbReplace::ReplaceCcbAllocateCpRamWriteFast(7u, &call.args);
        CHECK(alloc_out.skip_orig == 1u && alloc_out.ret_rax == before + 8u);
        CHECK(ccb.cmdptr == before + (2u + 6u) * 4u);
    }

    // Overflow test: cmdptr + reserve_bytes > endptr MUST NOT touch cmdptr and MUST return skip_orig == 0!
    {
        cb.cmdptr = cb.endptr - 8u; // Only 8 bytes left; setVsShader needs 116B, allocate needs >8B
        const u64 saved_cmdptr = cb.cmdptr;
        StackedFastCallArgs call{};
        call.args = {cb_va, reinterpret_cast<u64>(vs_regs), 0u, 0u, 0u, 0u};
        const auto out_vs = BbGnmDcbReplace::ReplaceSetVsShaderFast(7u, &call.args);
        CHECK(out_vs.skip_orig == 0u && cb.cmdptr == saved_cmdptr);

        call.args = {cb_va, 16u, 4u, 0u, 0u, 0u};
        const auto out_alloc = BbGnmDcbReplace::ReplaceAllocateFast(7u, &call.args);
        CHECK(out_alloc.skip_orig == 0u && cb.cmdptr == saved_cmdptr);
    }

    // Elide mode + NOP guard test
    {
        BbGnmDcbReplace::SetReplaceModeForTest(BbGnmDcbReplace::ReplaceMode::Elide);
        BbGnmDcbReplace::SetNopGuardForTest(true);
        cb.cmdptr = cb.beginptr;
        std::memset(mem.data(), 0xAA, 256);
        StackedFastCallArgs call{};
        call.args = {cb_va, reinterpret_cast<u64>(vs_regs), 0u, 0u, 0u, 0u};
        const auto out = BbGnmDcbReplace::ReplaceSetVsShaderFast(7u, &call.args);
        CHECK(out.skip_orig == 1u && cb.cmdptr == cb.beginptr + 116u);
        CHECK(mem[0] == (0xC0001000u | ((29u - 2u) << 16)));
        CHECK(mem[1] == BbGnmDcbReplace::kReplacedPm4Magic);

        // NOP_GUARD=0: pure cmdptr advance without writing to DCB memory
        BbGnmDcbReplace::SetNopGuardForTest(false);
        const u64 before_noguard = cb.cmdptr;
        const u32 idx = static_cast<u32>((before_noguard - cb.beginptr) >> 2);
        mem[idx] = 0x5A5A5A5Au;
        call.args = {cb_va, 0xFu, 0u, 0u, 0u, 0u};
        const auto out2 = BbGnmDcbReplace::ReplaceSetRenderTargetMaskFast(7u, &call.args);
        CHECK(out2.skip_orig == 1u && cb.cmdptr == before_noguard + 12u);
        CHECK(mem[idx] == 0x5A5A5A5Au);
    }

    BbGnmDcbReplace::ClearReplaceModeOverrideForTest();
    BbGnmDcbReplace::ClearNopGuardOverrideForTest();
    std::puts("[PASS] TestCommandBufferContracts");
}

// ---- Test 3: ZeroCp::AssembleSubmissionPlan + SyncHookDirectTo compatibility ------------------

void TestZeroCpAndHookDirectCompatibility() {
    using namespace BbCp;
    using namespace BbCp::ZeroCp;

    BbGnmDcbReplace::SetReplaceModeForTest(BbGnmDcbReplace::ReplaceMode::FastPm4);
    BbGnmDcbReplace::SetNopGuardForTest(true);
    BbGnmLib::SetMatchedSdkForTest(7u, 0x03508001u);

    alignas(64) std::array<u32, 1024> dcb_mem{};
    FakeCommandBuffer dcb{};
    dcb.beginptr = reinterpret_cast<u64>(dcb_mem.data());
    dcb.endptr = reinterpret_cast<u64>(dcb_mem.data() + dcb_mem.size());
    dcb.cmdptr = dcb.beginptr;
    const u64 dcb_va = reinterpret_cast<u64>(&dcb);

    alignas(64) std::array<u32, 256> ccb_mem{};
    FakeCommandBuffer ccb{};
    ccb.beginptr = reinterpret_cast<u64>(ccb_mem.data());
    ccb.endptr = reinterpret_cast<u64>(ccb_mem.data() + ccb_mem.size());
    ccb.cmdptr = ccb.beginptr;
    const u64 ccb_va = reinterpret_cast<u64>(&ccb);

    // Populate DCB through replace handlers
    u32 vs_regs[7] = {0x123400u, 0u, 0x00100020u, 0x00000004u, 0x11u, 0x22u, 0x33u};
    u32 ps_regs[12] = {0x567800u, 0u, 0x11u, 0x22u, 0x33u, 0x44u,
                       0x55u, 0x66u, 0x77u, 0x88u, 0x99u, 0xFu};
    u32 vsharp[4] = {0x1000u, 0x2000u, 0x3000u, 0x4000u};
    {
        StackedFastCallArgs call{};
        call.args = {dcb_va, reinterpret_cast<u64>(vs_regs), 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceSetVsShaderFast(7u, &call.args).skip_orig == 1u);

        call.args = {dcb_va, reinterpret_cast<u64>(ps_regs), 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceSetPsShader350Fast(7u, &call.args).skip_orig == 1u);

        call.args = {dcb_va, 2u /*Vs*/, 0u, reinterpret_cast<u64>(vsharp), 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceSetVsharpFast(7u, &call.args).skip_orig == 1u);

        call.args = {dcb_va, 4u /*TriList*/, 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceSetPrimitiveTypeFast(7u, &call.args).skip_orig == 1u);

        call.args = {dcb_va, 1u, 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceSetNumInstancesFast(7u, &call.args).skip_orig == 1u);

        call.args = {dcb_va, 36u, 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceDrawIndexAutoFast(7u, &call.args).skip_orig == 1u);
    }

    // Populate CCB through replace handlers (write 4 dwords to ConstRAM, dump to guest dst)
    alignas(16) std::array<u32, 4> ccb_src{0xCAFE0001u, 0xCAFE0002u, 0xCAFE0003u, 0xCAFE0004u};
    alignas(16) std::array<u32, 4> ccb_dst{};
    {
        StackedFastCallArgs call{};
        call.args = {ccb_va, 0x20u, reinterpret_cast<u64>(ccb_src.data()), 4u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceCcbWriteConstRamFast(7u, &call.args).skip_orig == 1u);
        call.args = {ccb_va, reinterpret_cast<u64>(ccb_dst.data()), 0x20u, 4u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceCcbDumpConstRamFast(7u, &call.args).skip_orig == 1u);
        call.args = {ccb_va, 0u, 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceCcbIncrementCeFast(7u, &call.args).skip_orig == 1u);
    }

    const u32 dcb_dwords = static_cast<u32>((dcb.cmdptr - dcb.beginptr) >> 2);
    const u32 ccb_dwords = static_cast<u32>((ccb.cmdptr - ccb.beginptr) >> 2);

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.allow_inline_draws = true;
    opts.reject_unmet_waits = true;

    AssembledSubmissionPlan plan{};
    AssembleSubmissionPlan(dcb.beginptr,
                           std::span<const u32>(dcb_mem.data(), dcb_dwords),
                           std::span<const u32>(ccb_mem.data(), ccb_dwords),
                           {}, {}, ce, opts, plan);
    CHECK(plan.Covered());
    CHECK(plan.total_draws == 1u);
    CHECK(plan.inline_uncovered_draws == 1u);
    CHECK(plan.ccb_dumps == 1u);
    CHECK(plan.ccb_staging_bytes.size() == 16u);
    CHECK(std::memcmp(plan.ccb_staging_bytes.data(), ccb_src.data(), 16u) == 0);

    // Verify key register deltas match expected VS/PS/V#/PrimitiveType values bit-for-bit.
    auto find_reg = [&](u32 word) -> std::pair<bool, u32> {
        bool found = false;
        u32 val = 0;
        for (const auto& d : plan.reg_deltas) {
            if (d.word == word) {
                found = true;
                val = d.value;
            }
        }
        return {found, val};
    };
    CHECK(find_reg(0x2C48u) == std::make_pair(true, vs_regs[0]));
    CHECK(find_reg(0x2C08u) == std::make_pair(true, ps_regs[0]));
    CHECK(find_reg(0x2C4Cu) == std::make_pair(true, vsharp[0]));
    CHECK(find_reg(0x2C4Fu) == std::make_pair(true, vsharp[3]));
    CHECK(find_reg(0xC242u) == std::make_pair(true, 4u));

    // Verify Elide-mode IT_NOP(kReplacedPm4Magic) packets are cleanly handled by both
    // ZeroCp::AssembleSubmissionPlan and GameVkDirect::SyncHookDirectTo!
    {
        BbGnmDcbReplace::SetReplaceModeForTest(BbGnmDcbReplace::ReplaceMode::Elide);
        BbGnmDcbReplace::SetNopGuardForTest(true);
        dcb.cmdptr = dcb.beginptr;
        StackedFastCallArgs call{};
        call.args = {dcb_va, reinterpret_cast<u64>(vs_regs), 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceSetVsShaderFast(7u, &call.args).skip_orig == 1u);
        call.args = {dcb_va, 36u, 0u, 0u, 0u, 0u};
        CHECK(BbGnmDcbReplace::ReplaceDrawIndexAutoFast(7u, &call.args).skip_orig == 1u);

        const u32 elide_dwords = static_cast<u32>((dcb.cmdptr - dcb.beginptr) >> 2);
        AssembledSubmissionPlan elide_plan{};
        AssembleSubmissionPlan(dcb.beginptr,
                               std::span<const u32>(dcb_mem.data(), elide_dwords),
                               {}, {}, {}, ce, opts, elide_plan);
        CHECK(elide_plan.Covered());
        CHECK(elide_plan.replaced_nop_packets == 1u);
        CHECK(elide_plan.total_draws == 1u);

        Vulkan::GameVkDirect::HookDirectStream hd{};
        Vulkan::GameVkDirect::SyncHookDirectTo(hd, nullptr, dcb.beginptr, dcb.endptr, dcb.cmdptr);
        CHECK(!hd.shadow_lost);
    }

    BbGnmDcbReplace::ClearReplaceModeOverrideForTest();
    BbGnmDcbReplace::ClearNopGuardOverrideForTest();
    std::puts("[PASS] TestZeroCpAndHookDirectCompatibility");
}

// ---- Test 4: False UnmetWaitLabel elimination (BB_ZERO_CP_ALLOW_UNMET_WAIT) -------------------

void EmitPm4(std::vector<u32>& out, BbCp::Op op, std::initializer_list<u32> body) {
    const u32 bw = static_cast<u32>(body.size());
    out.push_back(0xC0000000u | ((bw - 1u) << 16) | (static_cast<u32>(op) << 8));
    for (u32 w : body) {
        out.push_back(w);
    }
}

void TestUnmetWaitLabelDeferral() {
    using namespace BbCp;
    using namespace BbCp::ZeroCp;

    alignas(16) u32 label_word = 0u; // GPU has not written 1 yet
    alignas(16) u32 cond_word = 1u;
    const u64 label_va = reinterpret_cast<u64>(&label_word);
    const u64 cond_va = reinterpret_cast<u64>(&cond_word);

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.reject_unmet_waits = true;
    opts.allow_inline_draws = true;
    opts.allow_cond_exec = true;
    opts.allow_predication = true;

    // Case 1: WaitRegMem(unmet) -> SET_CONTEXT_REG -> DRAW_INDEX_AUTO (no COND_EXEC / PREDICATION)
    std::vector<u32> dcb_plain;
    // engine=0, mem_space=1 (bit 4), func=2 (EQUAL) -> 0x12u
    EmitPm4(dcb_plain, Op::WaitRegMem,
            {0x12u, u32(label_va), u32(label_va >> 32), 1u, 0xFFFFFFFFu, 10u});
    EmitPm4(dcb_plain, Op::SetContextReg, {0x008Eu, 0xFu});
    EmitPm4(dcb_plain, Op::DrawIndexAuto, {3u, 2u});

    // With BB_ZERO_CP_ALLOW_UNMET_WAIT=1 (default): Covered == true and PlanOpKind::WaitRegMem emitted!
    SetAllowUnmetWaitForTest(true);
    {
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x10000ull, dcb_plain, {}, {}, {}, ce, opts, plan);
        CHECK(plan.Covered());
        bool saw_wait = false;
        for (const auto& op : plan.ops) {
            if (op.kind == PlanOpKind::WaitRegMem) {
                saw_wait = true;
            }
        }
        CHECK(saw_wait);
        CHECK(plan.total_draws == 1u);
    }

    // With BB_ZERO_CP_ALLOW_UNMET_WAIT=0: legacy unconditional UnmetWaitLabel rejection.
    SetAllowUnmetWaitForTest(false);
    {
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x10000ull, dcb_plain, {}, {}, {}, ce, opts, plan);
        CHECK(!plan.Covered());
        CHECK(plan.uncovered == UncoveredReason::UnmetWaitLabel);
    }

    // Case 2: WaitRegMem(unmet) -> COND_EXEC: MUST safely reject with UnmetWaitLabel even when
    // BB_ZERO_CP_ALLOW_UNMET_WAIT=1!
    SetAllowUnmetWaitForTest(true);
    {
        std::vector<u32> dcb_cond = dcb_plain;
        EmitPm4(dcb_cond, Op::CondExec, {u32(cond_va), u32(cond_va >> 32), 0u, 0u});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x10000ull, dcb_cond, {}, {}, {}, ce, opts, plan);
        CHECK(!plan.Covered());
        CHECK(plan.uncovered == UncoveredReason::UnmetWaitLabel);
    }

    // Case 3: WaitRegMem(unmet) -> active SET_PREDICATION: MUST safely reject with UnmetWaitLabel!
    {
        std::vector<u32> dcb_pred = dcb_plain;
        // SET_PREDICATION: lo, hi | (op=3 << 16) (bool64 active predication)
        EmitPm4(dcb_pred, Op::SetPredication,
                {u32(cond_va), (u32(cond_va >> 32) & 0xFFFFu) | (3u << 16)});
        AssembledSubmissionPlan plan{};
        AssembleSubmissionPlan(0x10000ull, dcb_pred, {}, {}, {}, ce, opts, plan);
        CHECK(!plan.Covered());
        CHECK(plan.uncovered == UncoveredReason::UnmetWaitLabel);
    }

    std::puts("[PASS] TestUnmetWaitLabelDeferral");
}

} // namespace

int main() {
    TestFastReplaceTrampoline();
    TestCommandBufferContracts();
    TestZeroCpAndHookDirectCompatibility();
    TestUnmetWaitLabelDeferral();
    std::puts("gnm dcb replace tests: ALL PASSED");
    return 0;
}

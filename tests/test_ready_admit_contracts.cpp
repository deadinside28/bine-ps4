// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: unit test for BB_GNM_LIB_ADMIT_CONTRACTS (O(1) admission contracts from libGnm + libc).
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <vector>

#include "cp/cp_pm4.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "render/v2_ready.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "shader/v2/plan/plan.h"

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

void TestDisabledBaseline() {
    BbGnmAdmitContracts::ResetForTest();
    BbGnmAdmitContracts::SetEnabledForTest(0);
    Check(!BbGnmAdmitContracts::Enabled(), "Enabled() should be false when forced off");

    constexpr u64 kBase = 0x100000000ull;
    BbGnmAdmitContracts::NoteCbAllocSlice(kBase, 256);
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kBase, 256),
          "IsOneShotCbRange must be false when BB_GNM_LIB_ADMIT_CONTRACTS is disabled");

    const std::array<u32, 4> dummy_ccb = {
        (3u << 30) | (2u << 16) | (0x81u << 8), // WRITE_CONST_RAM
        0x0,
        0x11111111,
        0x22222222,
    };
    Check(!BbGnmAdmitContracts::ObservePairedCcb(dummy_ccb, kBase, kBase + 0x10000),
          "ObservePairedCcb must return false when BB_GNM_LIB_ADMIT_CONTRACTS is disabled");
}

void TestNeighboringCbAllocSlicesSame64KChunk() {
    BbGnmAdmitContracts::ResetForTest();
    BbGnmAdmitContracts::SetEnabledForTest(1);
    Check(BbGnmAdmitContracts::Enabled(), "Enabled() should be true");

    // Two slices inside the exact same 64-KiB chunk (0x200010000 >> 16 == 0x200010100 >> 16 == 0x20001).
    constexpr u64 kChunkBase = 0x200010000ull;
    constexpr u64 kSlice1 = kChunkBase;
    constexpr u64 kSlice2 = kChunkBase + 0x100ull;
    constexpr u32 kSliceBytes = 256;

    // Initially neither slice is recorded.
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Unrecorded Slice1 should not be one-shot");
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice2, kSliceBytes),
          "Unrecorded Slice2 should not be one-shot");

    // Register Slice 1.
    BbGnmAdmitContracts::NoteCbAllocSlice(kSlice1, kSliceBytes);
    Check(BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Slice 1 should be recognized as one-shot CB range");
    Check(BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1 + 16, 64),
          "Sub-range of Slice 1 should be recognized as one-shot");
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice2, kSliceBytes),
          "Slice 2 is still unrecorded");

    // Register Slice 2 in the same 64-KiB chunk (simulating next allocateFromCommandBuffer call).
    BbGnmAdmitContracts::NoteCbAllocSlice(kSlice2, kSliceBytes);

    // Both adjacent slices in the same 64-KiB chunk must be admitted concurrently in O(1)
    // without invalidating each other and without triggering mprotect / ChunkEpoch faults.
    Check(BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Slice 1 must remain valid after Slice 2 registration");
    Check(BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice2, kSliceBytes),
          "Slice 2 must be valid concurrently");

    // Unallocated memory in the same chunk must NOT be admitted.
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kChunkBase + 0x200ull, 256),
          "Unallocated range in the chunk must not be one-shot");

    // External garlic/heap memory outside CB must NOT be admitted.
    constexpr u64 kExternalHeap = 0x700000000ull;
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kExternalHeap, 256),
          "External pointer outside CB must not be one-shot");

    // Range spanning past slice boundary must NOT be admitted.
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes * 2),
          "Range overflowing slice boundary must not be admitted");

    // Submissions' direct DCB range [dcb_lo, dcb_hi) is admitted directly.
    constexpr u64 kDcbLo = 0x300000000ull;
    constexpr u64 kDcbHi = 0x300040000ull; // 256 KiB
    Check(BbGnmAdmitContracts::IsOneShotCbRange(kDcbLo, kDcbHi, 0, 0, kDcbLo + 0x1000, 512),
          "Range within submitted DCB must be admitted as one-shot");

    // GPU command write taint protects against GPU writes into the arena.
    BbGnmAdmitContracts::NoteGpuCommandWrite(kSlice1, 64);
    Check(!BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Tainted page must not be treated as one-shot without traps");

    // Another page far away remains untainted.
    constexpr u64 kUntaintedPage = 0x200050000ull;
    BbGnmAdmitContracts::NoteCbAllocSlice(kUntaintedPage, 256);
    Check(BbGnmAdmitContracts::IsOneShotCbRange(0, 0, 0, 0, kUntaintedPage, 256),
          "Untainted page must remain valid");
}

void TestPairedCcbWriteAndDump() {
    BbGnmAdmitContracts::ResetForTest();
    BbGnmAdmitContracts::SetEnabledForTest(1);
    Vulkan::V2Ready::InitializeForUnitTest();
    Vulkan::V2Ready::ResetCeForUnitTest();

    constexpr u64 kDcbLo = 0x800000000ull; // Shader::PageTableBase
    constexpr u64 kDcbSize = 0x40000;
    constexpr u64 kDcbHi = kDcbLo + kDcbSize;
    constexpr u64 kDstVa = kDcbLo + 0x200;

    void* mapped = ::mmap(reinterpret_cast<void*>(kDcbLo), kDcbSize,
                          PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    Check(mapped != MAP_FAILED, "mmap at PageTableBase failed");

    // Construct a valid paired CCB:
    // 1. IT_WRITE_CONST_RAM (0x81): 4 body words (offset=0, data words 1..3).
    // 2. IT_DUMP_CONST_RAM (0x83): 4 body words (offset=0, 4 dwords/16 bytes, dst_va).
    std::vector<u32> ccb;
    // WRITE_CONST_RAM: header + offset + 3 data words = 5 words total.
    // Body words = 4, header raw = (3 << 30) | ((4 - 1) << 16) | (0x81 << 8)
    ccb.push_back((3u << 30) | (3u << 16) | (0x81u << 8));
    ccb.push_back(0); // ram offset 0
    ccb.push_back(0xCAFEBABE);
    ccb.push_back(0xDEADBEEF);
    ccb.push_back(0x12345678);

    // DUMP_CONST_RAM: header + dump_offset + (bytes/4) + addr_lo + addr_hi = 5 words total.
    // Body words = 4, header raw = (3 << 30) | ((4 - 1) << 16) | (0x83 << 8)
    ccb.push_back((3u << 30) | (3u << 16) | (0x83u << 8));
    ccb.push_back(0); // ram offset 0
    ccb.push_back(4); // 4 dwords = 16 bytes
    ccb.push_back(static_cast<u32>(kDstVa & 0xFFFFFFFFull));
    ccb.push_back(static_cast<u32>(kDstVa >> 32));

    const bool ok = BbGnmAdmitContracts::ObservePairedCcb(ccb, kDcbLo, kDcbHi, nullptr);
    Check(ok, "ObservePairedCcb should succeed on valid paired CCB");
    Check(BbGnmAdmitContracts::CcbOneShotDumps() == 1, "Expected 1 one-shot CCB dump");
    Check(BbGnmAdmitContracts::CcbTaintedDumps() == 0, "Expected 0 tainted CCB dumps");
    Check(!Vulkan::V2Ready::TouchesCeRange(kDstVa, 16),
          "One-shot dump in CB arena must not be marked as touching/tainted CE");

    // Now emit a second dump to the SAME destination address (overwrite / reuse).
    std::vector<u32> overwrite_ccb;
    overwrite_ccb.push_back((3u << 30) | (3u << 16) | (0x83u << 8));
    overwrite_ccb.push_back(0);
    overwrite_ccb.push_back(4);
    overwrite_ccb.push_back(static_cast<u32>(kDstVa & 0xFFFFFFFFull));
    overwrite_ccb.push_back(static_cast<u32>(kDstVa >> 32));

    const bool ok2 = BbGnmAdmitContracts::ObservePairedCcb(overwrite_ccb, kDcbLo, kDcbHi, nullptr);
    Check(ok2, "Second ObservePairedCcb should succeed");
    Check(BbGnmAdmitContracts::CcbTaintedDumps() >= 1,
          "Reused destination must be counted as tainted CCB dump");
    Check(Vulkan::V2Ready::TouchesCeRange(kDstVa, 16),
          "Reused destination must be marked as touching CE range for StageTouchesCe");
    ::munmap(mapped, kDcbSize);
}

void TestEarlyPrewarmTsharpSsharp() {
    BbGnmAdmitContracts::ResetForTest();
    BbGnmAdmitContracts::SetEnabledForTest(1);

    const u32 kSampleUsage = static_cast<u32>(GcnV2::Plan::UsageSample);

    const std::array<u32, 8> img_words = {
        0x10000000, 0x00000000, 0x00100000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000
    };
    BbGnmAdmitContracts::PrewarmImageWords(img_words);
    BbResources::ReadyValues::ImageValue out_img{};
    const bool hit_img = BbGnmAdmitContracts::LookupPrewarmedImage(img_words, kSampleUsage, false, out_img);
    Check(hit_img, "Prewarmed image descriptor should be found in lock-free cache");
    Check(BbGnmAdmitContracts::PrewarmImageHits() == 1, "Expected 1 prewarm image hit");

    const std::array<u32, 4> smp_words = {0x00001000, 0x00002000, 0x00000000, 0x00000000};
    BbGnmAdmitContracts::PrewarmSamplerWords(smp_words);
    BbResources::ReadyValues::SamplerValue out_smp{};
    const bool hit_smp = BbGnmAdmitContracts::LookupPrewarmedSampler(smp_words, kSampleUsage, 0, out_smp);
    Check(hit_smp, "Prewarmed sampler descriptor should be found in lock-free cache");
    Check(BbGnmAdmitContracts::PrewarmSamplerHits() == 1, "Expected 1 prewarm sampler hit");
}

} // namespace

int main() {
    TestDisabledBaseline();
    TestNeighboringCbAllocSlicesSame64KChunk();
    TestPairedCcbWriteAndDump();
    TestEarlyPrewarmTsharpSsharp();
    std::printf("PASS: test_ready_admit_contracts\n");
    return 0;
}

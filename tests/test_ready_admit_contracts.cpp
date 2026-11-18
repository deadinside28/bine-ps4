// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: unit test for BB_GNM_LIB_ADMIT_CONTRACTS (O(1) admission contracts from libGnm + libc).
#include <sys/mman.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "cp/cp_pm4.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "shader/v2/plan/plan.h"

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace Contracts = BbGnmAdmitContracts;

void Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

constexpr u64 kPageTableBase = 0x800000000ull; // Shader::PageTableBase
constexpr u32 kOpDumpConstRam = 0x83;
constexpr u32 kOpDumpConstRamOffset = 0x9E;
constexpr u32 kOpSetBase = 0x11;
constexpr u32 kOpIndirectBufferConst = 0x33;
constexpr u32 kOpWriteConstRam = 0x81;
constexpr u32 kOpWaitOnDe = 0x88;

u32 Header(u32 opcode, u32 body_words) {
    return (3u << 30) | ((body_words - 1u) << 16) | (opcode << 8);
}

void PushDump(std::vector<u32>& ccb, u64 dst_va, u32 dwords) {
    ccb.push_back(Header(kOpDumpConstRam, 4));
    ccb.push_back(0);
    ccb.push_back(dwords);
    ccb.push_back(static_cast<u32>(dst_va & 0xFFFFFFFFull));
    ccb.push_back(static_cast<u32>(dst_va >> 32));
}

void PushDumpOffset(std::vector<u32>& ccb, u32 dst_offset, u32 dwords) {
    ccb.push_back(Header(kOpDumpConstRamOffset, 3));
    ccb.push_back(0);
    ccb.push_back(dwords);
    ccb.push_back(dst_offset);
}

void PushSetBase(std::vector<u32>& ccb, u64 base) {
    ccb.push_back(Header(kOpSetBase, 3));
    ccb.push_back(2); // index 2: the constant engine's destination base
    ccb.push_back(static_cast<u32>(base & 0xFFFFFFFFull));
    ccb.push_back(static_cast<u32>(base >> 32));
}

void Fresh(int enabled = 1) {
    static const bool initialized = [] {
        Vulkan::V2Ready::InitializeForUnitTest();
        return true;
    }();
    (void)initialized;
    Contracts::ResetForTest();
    Contracts::SetEnabledForTest(enabled);
    Vulkan::V2Ready::ResetCeForUnitTest();
}

void TestDisabledBaseline() {
    Fresh(0);
    Check(!Contracts::Enabled(), "Enabled() should be false when forced off");

    constexpr u64 kBase = 0x100000000ull;
    Contracts::NoteCbAllocSlice(kBase, 256);
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kBase, 256),
          "IsOneShotCbRange must be false when BB_GNM_LIB_ADMIT_CONTRACTS is disabled");
    // Even a DCB range the draw owns is not one-shot with the flag off.
    Check(!Contracts::IsOneShotCbRange(kBase, kBase + 0x1000, 0, 0, kBase + 16, 16),
          "no contract range without the flag");

    Contracts::NoteGpuCommandWrite(kBase, 64); // an inline no-op
    Contracts::SetEnabledForTest(1);
    Contracts::NoteCbAllocSlice(kBase, 256);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kBase, 256),
          "a write noted while the flag was off must not have tainted anything");

    Contracts::SetEnabledForTest(0);
    const std::array<u32, 4> dummy_ccb = {Header(kOpWriteConstRam, 3), 0, 0x11111111, 0x22222222};
    Check(!Contracts::ObservePairedCcb(dummy_ccb),
          "ObservePairedCcb must return false when BB_GNM_LIB_ADMIT_CONTRACTS is disabled");
    // The prewarm entry points are inline no-ops that never touch the pointer.
    Contracts::PrewarmImageFromGuest(0x12345678ull);
    Contracts::PrewarmSamplerFromGuest(0x12345678ull);
    Check(Contracts::PrewarmImageHits() == 0, "no prewarm without the flag");
}

void TestNeighboringCbAllocSlicesSame64KChunk() {
    Fresh();
    Check(Contracts::Enabled(), "Enabled() should be true");

    // Two slices inside the exact same 64-KiB chunk.
    constexpr u64 kChunkBase = 0x200010000ull;
    constexpr u64 kSlice1 = kChunkBase;
    constexpr u64 kSlice2 = kChunkBase + 0x100ull;
    constexpr u32 kSliceBytes = 256;

    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Unrecorded Slice1 should not be one-shot");

    Contracts::NoteCbAllocSlice(kSlice1, kSliceBytes);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Slice 1 should be recognized as one-shot CB range");
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1 + 16, 64),
          "Sub-range of Slice 1 should be recognized as one-shot");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice2, kSliceBytes),
          "Slice 2 is still unrecorded");

    Contracts::NoteCbAllocSlice(kSlice2, kSliceBytes);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Slice 1 must remain valid after Slice 2 registration");
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice2, kSliceBytes),
          "Slice 2 must be valid concurrently");

    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kChunkBase + 0x200ull, 256),
          "Unallocated range in the chunk must not be one-shot");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, 0x700000000ull, 256),
          "External pointer outside CB must not be one-shot");

    // The real span the draw reads from the table: a root span that leaves the slice is refused,
    // whatever the width of the one word collected inside it.
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes * 2),
          "Range overflowing slice boundary must not be admitted");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, 4096),
          "A root span far past the slice is not one-shot, though its first word is");
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, 4),
          "A single word of the slice is");

    // The submission's own DCB range [dcb_lo, dcb_hi) and a called buffer's range.
    constexpr u64 kDcbLo = 0x300000000ull;
    constexpr u64 kDcbHi = 0x300040000ull;
    Check(Contracts::IsOneShotCbRange(kDcbLo, kDcbHi, 0, 0, kDcbLo + 0x1000, 512),
          "Range within submitted DCB must be admitted as one-shot");
    Check(!Contracts::IsOneShotCbRange(kDcbLo, kDcbHi, 0, 0, kDcbHi - 16, 64),
          "A span crossing the end of the DCB must not be admitted");
    Check(Contracts::IsOneShotCbRange(kDcbLo, kDcbHi, 0x310000000ull, 0x310001000ull,
                                      0x310000100ull, 64),
          "A range inside the called buffer is the draw's own memory too");

    // A slice that does not fit in whole dwords loses its tail, it never gains bytes.
    constexpr u64 kOdd = 0x200030000ull;
    Contracts::NoteCbAllocSlice(kOdd, 10);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kOdd, 8), "the whole dwords of an odd slice");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kOdd, 12), "an odd slice is not rounded up");

    Contracts::NoteGpuCommandWrite(kSlice1, 64);
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice1, kSliceBytes),
          "Tainted page must not be treated as one-shot without traps");

    constexpr u64 kUntaintedPage = 0x200050000ull;
    Contracts::NoteCbAllocSlice(kUntaintedPage, 256);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kUntaintedPage, 256),
          "Untainted page must remain valid");
}

// The arena epoch: a recorded slice lives for the epoch it was made in and one more, a reused
// address is never answered from the older record, and an epoch lap leaves nothing live.
void TestArenaEpochAndAddressReuse() {
    Fresh();
    constexpr u64 kRing = 0x400010000ull;
    constexpr u64 kBeside = 0x400020000ull;
    Contracts::NoteCbAllocSlice(kRing, 256);
    Contracts::NoteCbAllocSlice(kBeside, 256);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256), "recorded in this epoch");
    Contracts::AdvanceEpoch(); // one frame boundary
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256),
          "still live one boundary later (the draw is admitted after the next frame starts)");
    Contracts::AdvanceEpoch(); // two boundaries: the DCB ring may be reused by now
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256),
          "a slice two boundaries old must not vouch for reused memory");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kBeside, 256), "nor its neighbours");

    // The ring turns over: the same address is a slice again, recorded in the new epoch.
    Contracts::NoteCbAllocSlice(kRing, 256);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256), "re-recorded after the wrap");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kBeside, 256),
          "the neighbour was not re-allocated and stays unknown");

    // A different shape at the same address replaces the old one in the new epoch.
    Contracts::NoteCbAllocSlice(kRing, 64);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 64), "the new, smaller slice");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256),
          "the old, larger slice does not survive the reuse");

    // A lap of the 8-bit epoch (more than 255 boundaries) with the entry never refreshed.
    Contracts::NoteCbAllocSlice(kBeside, 256);
    for (int i = 0; i < 600; ++i) {
        Contracts::AdvanceEpoch();
        if (i >= 2) {
            Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kBeside, 256),
                  "an old record must never look live again after an epoch lap");
        }
    }

    // A mapping that goes away takes every record with it.
    Contracts::NoteCbAllocSlice(kRing, 256);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256), "recorded");
    Contracts::NoteAddressSpaceChanged();
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kRing, 256),
          "an unmapped address space forgets the arena");
}

// GPU command-write taint: exact, with no eviction, no overflow and no cap on the range.
void TestGpuTaintIsExact() {
    Fresh();
    constexpr u64 kBase = 0x500000000ull;
    // 100k distinct pages, far past any set associativity a hash table would have kept.
    for (u64 page = 0; page < 100000; ++page) {
        Contracts::NoteGpuCommandWrite(kBase + page * 0x2000, 4); // every other page
    }
    for (u64 page = 0; page < 100000; ++page) {
        Contracts::NoteCbAllocSlice(kBase + page * 0x2000 + 0x1000, 64); // untouched pages
    }
    u64 wrongly_clean = 0;
    for (u64 page = 0; page < 100000; ++page) {
        Contracts::NoteCbAllocSlice(kBase + page * 0x2000, 64);
        wrongly_clean += Contracts::IsOneShotCbRange(0, 0, 0, 0, kBase + page * 0x2000, 64);
    }
    Check(wrongly_clean == 0, "no tainted page was forgotten");
    // The slice table may forget a slice (a miss costs an admission); the taint may not.
    Contracts::NoteCbAllocSlice(kBase + 0x1000, 64);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kBase + 0x1000, 64),
          "a page never written stays admissible");

    // A DMA over more than 1 MiB taints its tail too.
    Fresh();
    constexpr u64 kDma = 0x600000000ull;
    Contracts::NoteGpuCommandWrite(kDma, 8ull << 20);
    Contracts::NoteCbAllocSlice(kDma + (8ull << 20) - 64, 64);
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kDma + (8ull << 20) - 64, 64),
          "the last bytes of an 8 MiB DMA are tainted");
    Contracts::NoteCbAllocSlice(kDma + (8ull << 20), 64);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kDma + (8ull << 20), 64),
          "the byte after the DMA is not");
    Check(!Contracts::IsOneShotCbRange(kDma, kDma + (16ull << 20), 0, 0, kDma + (3ull << 20), 16),
          "a DCB range does not excuse a GPU-written page");
}

// The admission read a table; a GPU write or a CE dump that lands after that must refuse the
// draw when it is asked again (the publish moment and BeginDraw).
void TestOneShotRangesRecheck() {
    Fresh();
    constexpr u64 kSlice = 0x700010000ull;
    Contracts::NoteCbAllocSlice(kSlice, 256);
    Contracts::OneShotRanges ranges;
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kSlice, 128), "admitted");
    Check(ranges.Add(kSlice, 128), "range kept");
    Check(Contracts::OneShotRangesClean(ranges), "clean right after the admission");

    // Two words of one table merge into one range.
    Check(ranges.Add(kSlice + 64, 128) && ranges.count == 1, "overlapping ranges merge");
    Check(ranges.Add(kSlice + 192, 16) && ranges.count == 1, "adjacent ranges merge");
    Check(ranges.Add(0x700090000ull, 16) && ranges.count == 2, "a distinct table is its own range");
    for (u32 i = 0; i < Contracts::OneShotRanges::kMax; ++i) {
        (void)ranges.Add(0x710000000ull + u64(i) * 0x10000, 16);
    }
    Check(!ranges.Add(0x7F0000000ull, 16), "a full set refuses (the draw takes the chunk path)");

    Contracts::OneShotRanges one;
    Check(one.Add(kSlice, 128), "one range");
    Contracts::NoteGpuCommandWrite(kSlice + 100, 4); // the CP wrote into the table after the read
    Check(!Contracts::OneShotRangesClean(one), "a late GPU write refuses the draw");

    Contracts::OneShotRanges ce;
    constexpr u64 kCeSlice = kPageTableBase + 0x10000;
    Contracts::NoteCbAllocSlice(kCeSlice, 256);
    Check(ce.Add(kCeSlice, 128), "ce range");
    Check(Contracts::OneShotRangesClean(ce), "clean before the dump");
    std::vector<u32> ccb;
    PushDump(ccb, kCeSlice + 64, 4);
    Check(Contracts::ObservePairedCcb(ccb), "the CCB parsed");
    Check(!Contracts::OneShotRangesClean(ce), "a CE dump into the slice refuses the draw");
}

// The CCB walk: it taints what the constant engine will write, line by line, before the draws of
// the submission are admitted, and writes nothing itself.
void TestPairedCcbTaintsDumps() {
    Fresh();
    constexpr u64 kDcbLo = kPageTableBase;
    constexpr u64 kDcbSize = 0x40000;
    constexpr u64 kDst = kDcbLo + 0x200;

    void* mapped = ::mmap(reinterpret_cast<void*>(kDcbLo), kDcbSize, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    Check(mapped != MAP_FAILED, "mmap at PageTableBase failed");
    auto* guest = static_cast<volatile u32*>(mapped);
    guest[0x200 / 4] = 0xA5A5A5A5u;

    std::vector<u32> ccb;
    ccb.push_back(Header(kOpWriteConstRam, 4));
    ccb.push_back(0);
    ccb.push_back(0xCAFEBABE);
    ccb.push_back(0xDEADBEEF);
    ccb.push_back(0x12345678);
    PushDump(ccb, kDst, 4);

    Contracts::NoteCbAllocSlice(kDst, 64);
    Contracts::NoteCbAllocSlice(kDst + 0x1000, 64);
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kDst, 16), "a clean slice before the walk");
    Check(Contracts::ObservePairedCcb(ccb), "a valid paired CCB parses");
    Check(Contracts::CcbDumpsNoted() == 1, "one dump noted");
    Check(guest[0x200 / 4] == 0xA5A5A5A5u, "the walk writes nothing into guest memory");
    Check(Vulkan::V2Ready::TouchesCeRange(kDst, 16), "the dump's lines are CE-touched");
    Check(!Vulkan::V2Ready::TouchesCeRange(kDst + 64, 64),
          "the next 64-byte line of the same 64 KiB chunk is not");
    Check(!Vulkan::V2Ready::TouchesCeRange(kDst - 64, 64), "nor the one before");
    Check(!Contracts::IsOneShotCbRange(0, 0, 0, 0, kDst, 16),
          "a CE-dumped slice is never one-shot: the dump lands later, on the GPU thread");
    Check(Contracts::IsOneShotCbRange(0, 0, 0, 0, kDst + 0x1000, 64),
          "a neighbouring slice in the same chunk is unaffected");
    ::munmap(mapped, kDcbSize);
}

void TestPairedCcbSetBaseAndOffsetDump() {
    Fresh();
    std::vector<u32> ccb;
    PushSetBase(ccb, kPageTableBase + 0x100000);
    PushDumpOffset(ccb, 0x240, 4);
    Check(Contracts::ObservePairedCcb(ccb), "SET_BASE + DUMP_CONST_RAM_OFFSET parse");
    Check(Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x100240, 16), "base + offset tainted");
    Check(!Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x240, 16), "not the bare offset");

    // The base persists into the next submission (the engine keeps it).
    std::vector<u32> next;
    PushDumpOffset(next, 0x400, 4);
    Check(Contracts::ObservePairedCcb(next), "the next submission reuses the base");
    Check(Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x100400, 16), "next dump tainted");

    // A CCB the walk cannot follow: nothing of it is recorded and the base becomes unknown.
    std::vector<u32> bad;
    PushDump(bad, kPageTableBase + 0x200000, 4);
    bad.push_back(Header(0x7F, 2)); // an opcode the constant engine does not run
    bad.push_back(0);
    bad.push_back(0);
    Check(!Contracts::ObservePairedCcb(bad), "an unknown opcode makes the walk incomplete");
    Check(!Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x200000, 16),
          "an incomplete walk records nothing (the constant engine's own accounting runs)");
    Check(Contracts::CcbWalksIncomplete() == 1, "the incomplete walk is counted");

    std::vector<u32> after;
    PushDumpOffset(after, 0x500, 4);
    Check(!Contracts::ObservePairedCcb(after), "the base is unknown after an incomplete walk");
    std::vector<u32> reset;
    PushSetBase(reset, kPageTableBase + 0x300000);
    PushDumpOffset(reset, 0x500, 4);
    Check(Contracts::ObservePairedCcb(reset), "SET_BASE makes it known again");
    Check(Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x300500, 16), "tainted again");

    // A wait on the draw engine only parses.
    std::vector<u32> waits;
    waits.push_back(Header(kOpWaitOnDe, 2));
    waits.push_back(1);
    waits.push_back(0);
    PushDump(waits, kPageTableBase + 0x400000, 4);
    Check(Contracts::ObservePairedCcb(waits), "WAIT_ON_DE_COUNTER_DIFF parses");
}

void TestPairedCcbOver256Dumps() {
    Fresh();
    std::vector<u32> ccb;
    constexpr u32 kDumps = 300;
    for (u32 i = 0; i < kDumps; ++i) {
        PushDump(ccb, kPageTableBase + 0x1000000 + u64(i) * 64, 4);
    }
    Check(Contracts::ObservePairedCcb(ccb), "a long CCB parses");
    Check(Contracts::CcbDumpsNoted() == kDumps, "every dump is noted, the ones past 256 too");
    bool all = true;
    for (u32 i = 0; i < kDumps; ++i) {
        all &= Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x1000000 + u64(i) * 64, 16);
    }
    Check(all, "all 300 dump destinations are CE-touched (no hole past the pending list)");
    Check(!Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x1000000 + u64(kDumps) * 64, 64),
          "the line after the last dump is not");
}

void TestPairedCcbIndirectBuffer() {
    Fresh();
    constexpr u64 kIbVa = 0x900000000ull;
    void* mapped = ::mmap(reinterpret_cast<void*>(kIbVa), 0x1000, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    Check(mapped != MAP_FAILED, "mmap of the called CCB failed");
    std::vector<u32> inner;
    PushDump(inner, kPageTableBase + 0x2000000, 4);
    for (std::size_t i = 0; i < inner.size(); ++i) {
        static_cast<u32*>(mapped)[i] = inner[i];
    }
    std::vector<u32> ccb;
    ccb.push_back(Header(kOpIndirectBufferConst, 3));
    ccb.push_back(static_cast<u32>(kIbVa & 0xFFFFFFFFull));
    ccb.push_back(static_cast<u32>(kIbVa >> 32));
    ccb.push_back(static_cast<u32>(inner.size()));
    Check(Contracts::ObservePairedCcb(ccb), "a called constant buffer is followed");
    Check(Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x2000000, 16),
          "its dump is tainted");
    ::munmap(mapped, 0x1000);

    // The same packet with the buffer gone: incomplete, no fault.
    Fresh();
    Contracts::NoteAddressSpaceChanged(); // what the unmap reports
    Check(!Contracts::ObservePairedCcb(ccb), "an unmapped called buffer is incomplete, not a fault");
    Check(!Vulkan::V2Ready::TouchesCeRange(kPageTableBase + 0x2000000, 16), "and records nothing");
}

void TestEarlyPrewarmTsharpSsharp() {
    Fresh();
    const u32 kSampleUsage = static_cast<u32>(GcnV2::Plan::UsageSample);

    const std::array<u32, 8> img_words = {0x10000000, 0x00000000, 0x00100000, 0x00000000,
                                          0x00000000, 0x00000000, 0x00000000, 0x00000000};
    Contracts::PrewarmImageWords(img_words);
    BbResources::ReadyValues::ImageValue out_img{};
    Check(Contracts::LookupPrewarmedImage(img_words, kSampleUsage, false, out_img),
          "Prewarmed image descriptor should be found in lock-free cache");
    Check(Contracts::PrewarmImageHits() == 1, "Expected 1 prewarm image hit");

    const std::array<u32, 4> smp_words = {0x00001000, 0x00002000, 0x00000000, 0x00000000};
    Contracts::PrewarmSamplerWords(smp_words);
    BbResources::ReadyValues::SamplerValue out_smp{};
    Check(Contracts::LookupPrewarmedSampler(smp_words, kSampleUsage, 0, out_smp),
          "Prewarmed sampler descriptor should be found in lock-free cache");
    Check(Contracts::PrewarmSamplerHits() == 1, "Expected 1 prewarm sampler hit");
}

// A sharp pointer the guest hands over is read guarded: a garbage one is a skipped preparation.
void TestPrewarmFromGuestPointers() {
    Fresh();
    const u32 kSampleUsage = static_cast<u32>(GcnV2::Plan::UsageSample);
    Contracts::PrewarmImageFromGuest(0x12345678ull); // the value gnm-lib-42-test passes
    Contracts::PrewarmSamplerFromGuest(0x12345678ull);
    Contracts::PrewarmImageFromGuest(0x1ull);
    Contracts::PrewarmImageFromGuest(0xFFFFFFFFFFFFF000ull);
    Contracts::PrewarmSamplerFromGuest(0x0000F00000000000ull);
    Contracts::PrewarmImageFromGuest(0x12345679ull); // unaligned
    Check(Contracts::PrewarmImageHits() == 0 && Contracts::PrewarmSamplerHits() == 0,
          "garbage pointers prepare nothing and do not fault");

    // The memory layer names addresses below 2^40: map the sharps there (a PIE image is above).
    constexpr u64 kSharpVa = 0xA00000000ull;
    void* mapped = ::mmap(reinterpret_cast<void*>(kSharpVa), 0x1000, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    Check(mapped != MAP_FAILED, "mmap of the sharps failed");
    const std::array<u32, 8> img = {0x10000000, 0, 0x00100000, 0, 0, 0, 0, 0};
    const std::array<u32, 4> smp = {0x00001000, 0x00002000, 0, 0};
    std::memcpy(mapped, img.data(), sizeof(img));
    std::memcpy(static_cast<char*>(mapped) + 0x100, smp.data(), sizeof(smp));
    Contracts::PrewarmImageFromGuest(kSharpVa);
    Contracts::PrewarmSamplerFromGuest(kSharpVa + 0x100);
    BbResources::ReadyValues::ImageValue out_img{};
    BbResources::ReadyValues::SamplerValue out_smp{};
    Check(Contracts::LookupPrewarmedImage(img, kSampleUsage, false, out_img),
          "a readable image pointer is prewarmed");
    Check(Contracts::LookupPrewarmedSampler(smp, kSampleUsage, 0, out_smp),
          "a readable sampler pointer is prewarmed");
    ::munmap(mapped, 0x1000);
}

// Writers collide on the same slots while readers look up: every hit must be a consistent
// snapshot of the descriptor asked for (run it under -fsanitize=thread for the memory model).
void TestPrewarmStress() {
    Fresh();
    const u32 kSampleUsage = static_cast<u32>(GcnV2::Plan::UsageSample);
    constexpr u32 kDescriptors = 3000; // over 1024 image slots: plenty of collisions
    std::vector<std::array<u32, 8>> images(kDescriptors);
    std::vector<u32> expected_spec(kDescriptors);
    std::vector<std::uint8_t> expected_ok(kDescriptors);
    for (u32 i = 0; i < kDescriptors; ++i) {
        images[i] = {0x10000000u + i * 0x40u, i * 7u, 0x00100000u + (i & 0xFFu), i,
                     0,                       0,      i * 3u,                    0};
        u32 spec = 0;
        std::uint8_t kind = 0;
        bool is_null = false;
        const bool ok = Vulkan::ShaderV2::MatchReadyImageSlot(
            std::span<const u32, 8>{images[i]}, static_cast<std::uint16_t>(kSampleUsage), false,
            spec, kind, is_null);
        expected_spec[i] = ok ? spec : 0;
        expected_ok[i] = ok ? 1 : 0;
    }
    std::atomic<bool> go{false};
    std::atomic<u64> bad{0};
    std::atomic<u64> hits{0};
    const auto worker = [&](u32 seed) {
        while (!go.load(std::memory_order_acquire)) {
        }
        u32 x = seed * 2654435761u + 1;
        for (u32 n = 0; n < 40000; ++n) {
            x = x * 1664525u + 1013904223u;
            const u32 i = (x >> 8) % kDescriptors;
            if ((n & 3u) == 0) {
                Contracts::PrewarmImageWords(images[i]);
            }
            BbResources::ReadyValues::ImageValue value{};
            if (Contracts::LookupPrewarmedImage(images[i], kSampleUsage, false, value)) {
                hits.fetch_add(1, std::memory_order_relaxed);
                if (value.matched != (expected_ok[i] != 0) ||
                    (value.matched && value.spec_key != expected_spec[i])) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (u32 t = 0; t < 6; ++t) {
        threads.emplace_back(worker, t + 1);
    }
    go.store(true, std::memory_order_release);
    for (auto& t : threads) {
        t.join();
    }
    Check(hits.load() > 0, "the stress found cached descriptors");
    Check(bad.load() == 0, "no torn or mismatched snapshot under contention");
}

} // namespace

int main() {
    TestDisabledBaseline();
    TestNeighboringCbAllocSlicesSame64KChunk();
    TestArenaEpochAndAddressReuse();
    TestGpuTaintIsExact();
    TestOneShotRangesRecheck();
    TestPairedCcbTaintsDumps();
    TestPairedCcbSetBaseAndOffsetDump();
    TestPairedCcbOver256Dumps();
    TestPairedCcbIndirectBuffer();
    TestEarlyPrewarmTsharpSsharp();
    TestPrewarmFromGuestPointers();
    TestPrewarmStress();
    std::printf("PASS: test_ready_admit_contracts\n");
    return 0;
}
